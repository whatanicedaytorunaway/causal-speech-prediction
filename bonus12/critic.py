"""Train-only waveform and complex-spectrum discriminators."""

import torch
from torch import nn
from torch.nn import functional as F


class Period(nn.Module):
    def __init__(self, p):
        super().__init__()
        self.p = p
        widths = [1, 16, 48, 96, 128, 128]
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(i, o, (5, 1), (3 if j < 4 else 1, 1), (2, 0)),
                nn.LeakyReLU(0.2),
            )
            for j, (i, o) in enumerate(zip(widths, widths[1:]))
        )
        self.last = nn.Conv2d(128, 1, (3, 1), padding=(1, 0))

    def forward(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            h = F.pad(x, (0, (-x.shape[1]) % self.p), mode="reflect").view(
                len(x), 1, -1, self.p
            )
            feats = []
            for block in self.blocks:
                h = block(h)
                feats.append(h)
            return feats, self.last(h).float()


class ComplexDisc(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n
        self.register_buffer("window", torch.hann_window(n))
        widths = [3, 24, 48, 72, 96]
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(i, o, (3, 5), (1 if j < 2 else 2, 2), (1, 2)),
                nn.LeakyReLU(0.2),
            )
            for j, (i, o) in enumerate(zip(widths, widths[1:]))
        )
        self.last = nn.Conv2d(96, 1, 3, padding=1)

    def forward(self, x):
        f = torch.fft.rfft(x.unfold(1, self.n, self.n // 4) * self.window, norm="ortho")
        mag = f.abs() + 0.002
        h = torch.cat(
            [
                mag.log().unsqueeze(-1),
                torch.view_as_real(f) / mag.unsqueeze(-1) ** 0.65,
            ],
            -1,
        ).permute(0, 3, 1, 2)
        feats = []
        for block in self.blocks:
            h = block(h)
            feats.append(h)
        return feats, self.last(h)
