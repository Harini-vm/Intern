"""
Generate captions for your own images with a trained model.

Usage:
    python caption.py path/to/image1.jpg [image2.jpg ...] --model caption_model.pt
"""

import argparse

import torch
from PIL import Image

from model import IMAGE_TRANSFORM, DecoderRNN, EncoderCNN, Vocabulary


def load(model_path, device):
    ckpt = torch.load(model_path, map_location=device)
    vocab = Vocabulary.from_state_dict(ckpt["vocab"])
    decoder = DecoderRNN(len(vocab)).to(device)
    decoder.load_state_dict(ckpt["decoder"])
    decoder.eval()
    encoder = EncoderCNN(pretrained=ckpt.get("pretrained", True)).to(device)
    return encoder, decoder, vocab


def caption_image(path, encoder, decoder, vocab, device, beam_size=3):
    img = IMAGE_TRANSFORM(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    return decoder.generate(encoder(img), vocab, beam_size=beam_size)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="caption_model.pt")
    ap.add_argument("--beam", type=int, default=3)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder, decoder, vocab = load(args.model, device)
    for path in args.images:
        print(f"{path}: {caption_image(path, encoder, decoder, vocab, device, args.beam)}")


if __name__ == "__main__":
    main()
