"""Frame synchronous time-frequency forecaster. Inputs end at the last observed hop."""

import torch
import torch.nn.functional as F
from torch import nn

from waveform.training.losses.criterion import Criterion


class Layer(nn.Module):
    def __init__(self, w, df, dt):
        super().__init__()
        self.df, self.dt = df, dt
        self.norm = nn.LayerNorm(w)
        self.proj = nn.Sequential(nn.Linear(w, 2 * w), nn.SiLU(), nn.Linear(2 * w, w))
        self.gain = nn.Parameter(torch.full((w,), 0.35))

    def forward(self, x):
        f, t = self.df, self.dt
        a, b, c, d = self.norm(x).chunk(4, -1)
        shift = torch.cat(
            [
                F.pad(a[:, :, :-f], (0, 0, f, 0)),
                F.pad(b[:, :, f:], (0, 0, 0, f)),
                F.pad(c[:, :-t], (0, 0, 0, 0, t, 0)) if t else c,
                d,
            ],
            -1,
        )
        return x + self.proj(shift) * self.gain


class Forecast(nn.Module):
    def __init__(self, w=192, depth=12, temporal=True):
        super().__init__()
        ts = (
            ([1, 0, 2, 0, 4, 0, 8, 0, 4, 0, 2, 0] * 2)[:depth]
            if temporal
            else [0] * depth
        )
        self.history = 6 + sum(ts)
        self.register_buffer("win", torch.hann_window(400))
        self.register_buffer("freq", torch.linspace(0, 1, 101).view(1, 1, 101, 1))
        self.net = nn.Sequential(
            nn.Linear(40, w),
            *[Layer(w, [1, 2, 4, 1, 8, 2][j % 6], t) for j, t in enumerate(ts)],
            nn.LayerNorm(w),
            nn.Linear(w, 4),
        )

    def forward(self, x):
        # x contains H+N-1 observations for N predictions
        x = x.reshape(len(x), -1, 200)
        a = torch.fft.rfft(x.contiguous(), norm="ortho").unfold(1, 6, 1)
        b = torch.fft.rfft(x.flatten(1).unfold(1, 400, 200) * self.win, norm="ortho")[
            :, :, ::2
        ].unfold(1, 5, 1)
        v = torch.cat([a, b], -1)
        rms = (x.square().mean(-1).unfold(1, 6, 1).mean(-1) + 1e-9).sqrt()[
            :, :, None, None
        ]
        mag = v.abs()
        s = mag.mean(-1, True) + 0.002 * rms
        u = torch.view_as_real(v) / s.unsqueeze(-1)
        phase = []
        for k in (5, 10):
            q, r = u[:, :, :, k], u[:, :, :, k - 1]
            re, im = q.unbind(-1)
            z, h = r.unbind(-1)
            phase.append(
                torch.stack(
                    [
                        (re**2 - im**2) * z + 2 * re * im * h,
                        2 * re * im * z - (re**2 - im**2) * h,
                    ],
                    -1,
                )
                / (q.square().sum(-1, True) + 0.05)
            )
        inp = torch.cat(
            [
                u.flatten(-2),
                mag / s,
                *phase,
                (s / rms).log(),
                self.freq.expand_as(s),
                ((mag[:, :, :, 5:6] + 0.01 * s) / (mag[:, :, :, 4:5] + 0.01 * s)).log(),
            ],
            -1,
        )
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
            out = self.net(inp)
        out = out.float()
        z = (
            out[:, :, :, :2]
            + out[:, :, :, 2:3] * phase[0]
            + out[:, :, :, 3:] * phase[1]
        ) * s
        z = z[:, self.history - 6 :].contiguous()
        return torch.fft.irfft(torch.view_as_complex(z), n=200, norm="ortho").flatten(1)


class Auditory(Criterion):
    def __init__(self, bark=1.0, elc=0.6):
        super().__init__(elc)
        self.bark = bark
        f = torch.arange(257) * 16000 / 512
        grid = 6 * torch.asinh(f / 600)
        mat = (1 - (grid[:, None] - torch.linspace(0, grid[-1], 42)).abs() / 0.5).relu()
        self.register_buffer("bank", mat / mat.sum(0).clamp_min(1e-7))

    def forward(self, y, t):
        s = t.square().mean(1, True).clamp_min(1e-7).sqrt()
        y, t = y / s, t / s
        err = 0.12 * (y - t).abs().mean()
        for n in (100, 200, 400, 800):

            def st(x):
                return torch.fft.rfft(
                    x.unfold(1, n, n // 4) * torch.hann_window(n, device=x.device),
                    norm="ortho",
                ).abs()

            a, b = st(y), st(t)
            err = err + ((a + 0.001) ** 0.4 - (b + 0.001) ** 0.4).abs().mean()

        def loud(x):
            spec = torch.fft.rfft(
                x.unfold(1, 512, 128) * torch.hann_window(512, device=x.device),
                norm="ortho",
            )
            return (spec.abs().square() @ self.bank + 1e-6) ** 0.23

        a, b = loud(y), loud(t)
        dist = (
            (a - b).abs()
            + 0.4 * (a - b).relu()
            + 0.5 * F.pad((a.diff(dim=1) - b.diff(dim=1)).abs(), (0, 0, 1, 0))
        )
        err = err + self.bark * (dist.square().mean(-1) + 1e-8).sqrt().mean()

        def env(x):
            f = self.features(x)
            return F.normalize(f - f.mean(1, True), dim=1, eps=0.01)

        elc = 1 - (env(y) * env(t)).sum(1).mean()
        return err + self.weight * elc, elc.detach()
