import torch
from torch import nn


class Critic(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n
        self.register_buffer("win", torch.hann_window(n))
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(i, o, (3, 5), (1 if j < 2 else 2, 2), (1, 2)),
                    nn.LeakyReLU(0.2),
                )
                for j, (i, o) in enumerate([(1, 16), (16, 32), (32, 48), (48, 64)])
            ]
        )
        self.final = nn.Conv2d(64, 1, 3, padding=1)

    def forward(self, x):
        z = torch.fft.rfft(x.unfold(1, self.n, self.n // 4) * self.win, norm="ortho")
        h = (z.abs() + 0.003).log()[:, None]
        feats = []
        for fn in self.blocks:
            h = fn(h)
            feats.append(h)
        return feats, self.final(h)
