"""Train-time periodicity critic and paired voicing constraints."""

import torch
from torch import nn
from torch.nn import functional as F


def lags(x):
    # Pre-emphasis attenuates broad formant power before measuring periodicity.
    x = x[:, 1:] - 0.87 * x[:, :-1]
    u = x.unfold(1, 800, 160)
    u = (u - u.mean(-1, True)) * torch.hann_window(800, device=u.device)
    raw = torch.fft.irfft(torch.fft.rfft(u, n=2048).abs().square(), n=2048)
    return raw[:, :, 32:288] / (raw[:, :, :1] + 0.001)


class Voicing(nn.Module):
    def __init__(self):
        super().__init__()
        sizes = [2, 24, 48, 80, 96]
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(i, o, (3, 7), (1 if j < 2 else 2, 3), (1, 3)),
                nn.LeakyReLU(0.2),
            )
            for j, (i, o) in enumerate(zip(sizes, sizes[1:]))
        )
        self.out = nn.Conv2d(96, 1, 3, padding=1)

    def forward(self, x):
        r = lags(x)
        z = torch.stack([5 * r, 10 * F.pad(r.diff(dim=1), (0, 0, 1, 0))], 1)
        feats = []
        for m in self.layers:
            z = m(z)
            feats.append(z)
        return feats, self.out(z)


def pitch_cost(y, t):
    a, b = lags(y), lags(t)
    # Supervise all lags and emphasize the target peak in strongly periodic speech.
    v, j = b.max(-1, keepdim=True)
    return (
        0.5 * (a - b).abs().mean()
        + ((a.gather(2, j) - v).abs() * v.clamp_min(0)).mean()
    )
