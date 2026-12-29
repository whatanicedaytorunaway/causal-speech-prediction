"""Train-only critic on auditory envelopes and their time modulation."""

import torch
from torch import nn


class Modulation(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("win", torch.hann_window(512))
        f = torch.arange(257) * 16000 / 512
        bins = torch.log1p(f / 700)
        points = torch.linspace(0, bins[-1], 64)
        weights = (1 - (bins[:, None] - points).abs() / points[1]).relu()
        self.register_buffer("bank", weights / weights.sum(0).clamp_min(1e-6))
        widths = [3, 24, 48, 96, 128]
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Conv2d(i, o, (5, 3), (2, 2), (2, 1)), nn.LeakyReLU(0.2))
            for i, o in zip(widths, widths[1:])
        )
        self.head = nn.Conv2d(128, 1, (5, 3), padding=(2, 1))

    def forward(self, x):
        s = torch.fft.rfft(x.unfold(1, 512, 128) * self.win, norm="ortho")
        a = (s.abs().square() @ self.bank + 1e-6).log()

        # Moving contrasts across 40 and 200 ms. No lookahead in the forecaster.
        def ac(k):
            return a - torch.nn.functional.avg_pool1d(
                a.transpose(1, 2), k, 1, k // 2, count_include_pad=False
            ).transpose(1, 2)

        h = torch.stack([0.2 * a, ac(5), ac(25)], 1)
        features = []
        for l in self.layers:
            h = l(h)
            features.append(h)
        return features, self.head(h)
