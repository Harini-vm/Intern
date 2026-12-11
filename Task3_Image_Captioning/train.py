"""
Train the captioning model on Flickr8k (or any dataset in the same format).

Dataset layout (Kaggle "Flickr8k" by adityajn105):
    data/Flickr8k/Images/*.jpg
    data/Flickr8k/captions.txt        <- CSV with header: image,caption

The original Flickr8k.token.txt format ("img.jpg#0<TAB>caption") is also accepted.

Step 1 extracts ResNet-50 features for every image once and caches them,
step 2 trains only the LSTM decoder on the cached features (fast, even on CPU).

Usage:
    python train.py --images data/Flickr8k/Images --captions data/Flickr8k/captions.txt --epochs 10
"""

import argparse
import csv
import os
import random
from collections import defaultdict

import torch
import torch.nn as nn
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

from model import IMAGE_TRANSFORM, DecoderRNN, EncoderCNN, Vocabulary


def load_captions(path):
    caps = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        first = f.readline()
        f.seek(0)
        if "\t" in first:  # Flickr8k.token.txt
            for line in f:
                if "\t" in line:
                    img, cap = line.rstrip("\n").split("\t", 1)
                    caps[img.split("#")[0]].append(cap)
        else:              # captions.txt CSV
            for row in csv.DictReader(f):
                caps[row["image"].strip()].append(row["caption"].strip())
    return dict(caps)


def extract_features(image_dir, names, cache_path, device, pretrained=True, batch_size=32):
    feats = torch.load(cache_path) if os.path.exists(cache_path) else {}
    todo = [n for n in names if n not in feats and os.path.exists(os.path.join(image_dir, n))]
    if todo:
        print(f"Extracting ResNet-50 features for {len(todo)} images...")
        encoder = EncoderCNN(pretrained=pretrained).to(device)
        for i in range(0, len(todo), batch_size):
            batch = todo[i:i + batch_size]
            imgs = torch.stack([IMAGE_TRANSFORM(Image.open(os.path.join(image_dir, n)).convert("RGB")) for n in batch])
            out = encoder(imgs.to(device)).cpu()
            for n, f in zip(batch, out):
                feats[n] = f
            print(f"  {min(i + batch_size, len(todo))}/{len(todo)}", end="\r")
        print()
        torch.save(feats, cache_path)
    return feats


def make_batches(pairs, batch_size, shuffle):
    if shuffle:
        random.shuffle(pairs)
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        feats = torch.stack([f for f, _ in chunk])
        caps = pad_sequence([c for _, c in chunk], batch_first=True, padding_value=0)
        yield feats, caps


def run_epoch(decoder, pairs, criterion, device, batch_size, optimizer=None):
    training = optimizer is not None
    decoder.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for feats, caps in make_batches(pairs, batch_size, shuffle=training):
            feats, caps = feats.to(device), caps.to(device)
            logits = decoder(feats, caps)
            loss = criterion(logits.reshape(-1, logits.size(-1)), caps.reshape(-1))
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(decoder.parameters(), 5.0)
                optimizer.step()
            total += loss.item() * len(caps)
            n += len(caps)
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/Flickr8k/Images")
    ap.add_argument("--captions", default="data/Flickr8k/captions.txt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-freq", type=int, default=3)
    ap.add_argument("--out", default="caption_model.pt")
    ap.add_argument("--no-pretrained", action="store_true", help="random encoder (only for quick smoke tests)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(42)
    torch.manual_seed(42)

    captions = load_captions(args.captions)
    feats = extract_features(args.images, list(captions), args.captions + ".features.pt",
                             device, pretrained=not args.no_pretrained)
    names = sorted(n for n in captions if n in feats)
    random.shuffle(names)
    split = max(1, int(len(names) * 0.9)) if len(names) > 1 else len(names)
    train_names, val_names = names[:split], names[split:]

    vocab = Vocabulary(args.min_freq)
    vocab.build(c for n in train_names for c in captions[n])
    print(f"Images: {len(names)} (train {len(train_names)}, val {len(val_names)}) | vocab size: {len(vocab)}")

    def pairs_for(ns):
        return [(feats[n], torch.tensor(vocab.encode(c))) for n in ns for c in captions[n]]

    train_pairs, val_pairs = pairs_for(train_names), pairs_for(val_names)

    decoder = DecoderRNN(len(vocab)).to(device)
    optimizer = torch.optim.Adam(decoder.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(decoder, train_pairs, criterion, device, args.batch_size, optimizer)
        va = run_epoch(decoder, val_pairs, criterion, device, args.batch_size) if val_pairs else tr
        print(f"Epoch {epoch:2d} | train loss {tr:.3f} | val loss {va:.3f}")
        if va < best:
            best = va
            torch.save({"decoder": decoder.state_dict(), "vocab": vocab.state_dict(),
                        "pretrained": not args.no_pretrained}, args.out)

    print(f"Saved best model to {args.out}")
    decoder.eval()
    for n in val_names[:3] or train_names[:3]:
        pred = decoder.generate(feats[n].unsqueeze(0).to(device), vocab)
        print(f"\n{n}\n  predicted: {pred}\n  reference: {captions[n][0]}")


if __name__ == "__main__":
    main()
