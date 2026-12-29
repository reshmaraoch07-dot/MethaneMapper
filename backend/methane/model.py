"""Small U-Net, and an ensemble of them that reports its own uncertainty."""
import json

import numpy as np
import torch
from torch import nn

from . import config as C
from .preprocess import N_CHANNELS


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.SiLU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.SiLU())


class UNet(nn.Module):
    def __init__(self, base=16):
        super().__init__()
        b = base
        self.d1, self.d2, self.d3 = block(N_CHANNELS, b), block(b, 2 * b), block(2 * b, 4 * b)
        self.u2, self.u1 = block(6 * b, 2 * b), block(3 * b, b)
        self.drop = nn.Dropout2d(0.1)
        self.out = nn.Conv2d(b, 1, 1)
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x):
        a = self.d1(x)
        b = self.d2(self.pool(a))
        c = self.drop(self.d3(self.pool(b)))
        b = self.u2(torch.cat([self.up(c), b], 1))
        return self.out(self.u1(torch.cat([self.up(b), a], 1)))[:, 0]


def entropy(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


class Ensemble:
    """Networks trained from different starts. Where they disagree, be unsure."""

    def __init__(self, nets, temperature=1.0):
        self.nets, self.temperature = nets, temperature
        for n in nets:
            n.eval()

    @torch.no_grad()
    def logits(self, x):
        h, w = x.shape[-2:]
        t = torch.from_numpy(np.pad(x, ((0, 0), (0, -h % 4), (0, -w % 4))))[None]
        return np.stack([n(t)[0, :h, :w].numpy() for n in self.nets])

    def predict(self, x, mask):
        """Plume probability per cell plus the two kinds of uncertainty (bits)."""
        p = 1 / (1 + np.exp(-self.logits(x) / self.temperature))
        mean = p.mean(0)
        aleatoric = entropy(p).mean(0)          # noise in the data itself
        epistemic = entropy(mean) - aleatoric   # disagreement between networks
        return tuple(np.where(mask, z, np.nan).astype("float32") for z in (mean, aleatoric, epistemic.clip(0)))

    def save(self):
        C.MODELS.mkdir(exist_ok=True)
        torch.save([n.state_dict() for n in self.nets], C.MODELS / "ensemble.pt")

    @classmethod
    def load(cls):
        meta = json.loads((C.MODELS / "calibration.json").read_text())
        nets = []
        for sd in torch.load(C.MODELS / "ensemble.pt", weights_only=True):
            n = UNet()
            n.load_state_dict(sd)
            nets.append(n)
        return cls(nets, meta["temperature"])
