"""
Image captioning model: pre-trained ResNet-50 encoder + LSTM decoder.
"""

import re
from collections import Counter

import torch
import torch.nn as nn
from torchvision import models, transforms

# ---------------------------------------------------------------------------
# Image preprocessing (ImageNet statistics, as expected by ResNet)
# ---------------------------------------------------------------------------
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
class Vocabulary:
    PAD, START, END, UNK = "<pad>", "<start>", "<end>", "<unk>"

    def __init__(self, min_freq=3):
        self.min_freq = min_freq
        self.itos = [self.PAD, self.START, self.END, self.UNK]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @staticmethod
    def tokenize(text):
        return re.findall(r"[a-z]+", text.lower())

    def build(self, sentences):
        counts = Counter(w for s in sentences for w in self.tokenize(s))
        for word, c in counts.items():
            if c >= self.min_freq and word not in self.stoi:
                self.stoi[word] = len(self.itos)
                self.itos.append(word)

    def encode(self, text):
        unk = self.stoi[self.UNK]
        return ([self.stoi[self.START]]
                + [self.stoi.get(w, unk) for w in self.tokenize(text)]
                + [self.stoi[self.END]])

    def decode(self, ids):
        words = []
        for i in ids:
            w = self.itos[i]
            if w == self.END:
                break
            if w not in (self.START, self.PAD):
                words.append(w)
        return " ".join(words)

    def __len__(self):
        return len(self.itos)

    def state_dict(self):
        return {"itos": self.itos, "min_freq": self.min_freq}

    @classmethod
    def from_state_dict(cls, d):
        v = cls(d["min_freq"])
        v.itos = d["itos"]
        v.stoi = {w: i for i, w in enumerate(v.itos)}
        return v


# ---------------------------------------------------------------------------
# Encoder: pre-trained ResNet-50 without the classification layer
# ---------------------------------------------------------------------------
class EncoderCNN(nn.Module):
    FEATURE_DIM = 2048

    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        resnet = models.resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # drop fc
        for p in self.backbone.parameters():
            p.requires_grad = False  # frozen feature extractor
        self.eval()

    @torch.no_grad()
    def forward(self, images):            # (B, 3, 224, 224)
        return self.backbone(images).flatten(1)  # (B, 2048)


# ---------------------------------------------------------------------------
# Decoder: LSTM language model conditioned on the image feature
# ---------------------------------------------------------------------------
class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, feature_dim=2048, embed_dim=256, hidden_dim=512, num_layers=1, dropout=0.3):
        super().__init__()
        self.feature_proj = nn.Sequential(nn.Linear(feature_dim, embed_dim), nn.ReLU(), nn.Dropout(dropout))
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, features, captions):
        """Teacher forcing. The image feature is fed as the first LSTM input.
        features: (B, 2048), captions: (B, T) starting with <start>.
        Returns logits (B, T, V) predicting captions shifted by one."""
        img = self.feature_proj(features).unsqueeze(1)          # (B, 1, E)
        words = self.embed(captions[:, :-1])                    # (B, T-1, E)
        out, _ = self.lstm(torch.cat([img, words], dim=1))      # (B, T, H)
        return self.fc(self.dropout(out))

    @torch.no_grad()
    def generate(self, feature, vocab, max_len=25, beam_size=3):
        """Beam-search caption for a single image feature (1, 2048)."""
        end_id = vocab.stoi[vocab.END]
        x = self.feature_proj(feature).unsqueeze(1)
        out, state = self.lstm(x)
        # first step must emit <start> in training layout; we feed it explicitly instead
        start = torch.tensor([[vocab.stoi[vocab.START]]], device=feature.device)
        out, state = self.lstm(self.embed(start), state)
        beams = [(0.0, [], state, out)]
        for _ in range(max_len):
            candidates = []
            for score, seq, st, o in beams:
                if seq and seq[-1] == end_id:
                    candidates.append((score, seq, st, o))
                    continue
                logp = torch.log_softmax(self.fc(o[:, -1]), dim=-1).squeeze(0)
                top_lp, top_id = logp.topk(beam_size)
                for lp, wid in zip(top_lp.tolist(), top_id.tolist()):
                    o2, st2 = self.lstm(self.embed(torch.tensor([[wid]], device=feature.device)), st)
                    candidates.append((score + lp, seq + [wid], st2, o2))
            # length-normalised ranking
            beams = sorted(candidates, key=lambda c: c[0] / max(len(c[1]), 1), reverse=True)[:beam_size]
            if all(b[1] and b[1][-1] == end_id for b in beams):
                break
        return vocab.decode(beams[0][1])
