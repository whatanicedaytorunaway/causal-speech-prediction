"""Within-window key/continuation memory. Time index j stores the observed j+1 outcome."""

import torch
from torch import nn

from waveform.training.models.forecast import Forecast


class Recall(nn.Module):
    def __init__(self, h, heads=12):
        super().__init__()
        self.n = heads
        self.query = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, h))
        self.key = nn.Linear(h, h)
        self.value = nn.Linear(h, h)
        self.project = nn.Linear(h, h)
        self.ff = nn.Sequential(
            nn.LayerNorm(h), nn.Linear(h, 3 * h), nn.GELU(), nn.Linear(3 * h, h)
        )
        self.bias = nn.Parameter(torch.zeros(heads, 53))

    def forward(self, x, keys, values, lags):
        def head(z):
            return z.unflatten(-1, (self.n, -1)).transpose(1, 2)

        q, k, v = head(self.query(x)), head(self.key(keys)), head(self.value(values))
        scores = (q @ k.transpose(-1, -2)) * (q.size(-1) ** -0.5)
        b = self.bias[:, (lags - 1).clamp(0, 52)]
        scores = scores.float() + b.masked_fill((lags < 1) | (lags > 53), float("-inf"))
        context = (scores.softmax(-1).to(v.dtype) @ v).transpose(1, 2).flatten(2)
        x = x + self.project(context)
        return x + self.ff(x)


class Archive(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.rep = nn.Sequential(nn.Linear(303, h), nn.GELU(), nn.LayerNorm(h))
        self.transition = nn.Sequential(nn.Linear(606, h), nn.GELU(), nn.LayerNorm(h))
        self.blocks = nn.ModuleList(Recall(h) for _ in range(3))
        self.out = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 101 * 16))

    def forward(self, u):
        idx = torch.arange(u.size(1), device=u.device)
        lag = idx[53:, None] - idx[None, :-1]
        reps = self.rep(u)
        h = reps[:, 53:]
        # Values represent actual observed changes. Never read the query's own outcome.
        values = self.transition(torch.cat([u[:, 1:], u[:, 1:] - u[:, :-1]], -1))
        for b in self.blocks:
            h = b(h, reps[:, :-1], values, lag)
        return self.out(h)


class Memory(Forecast):
    def __init__(self, w=192, depth=12, temporal=True, hidden=768):
        super().__init__(w, depth, temporal)
        self.local = self.history
        self.history = 80
        assert self.local == 27
        self.globalnet = Archive(hidden)
        self.condition = nn.Linear(16, w, bias=False)
        nn.init.zeros_(self.condition.weight)
        self.delta = nn.Sequential(nn.Linear(w, 128), nn.SiLU(), nn.Linear(128, 4))
        nn.init.zeros_(self.delta[-1].weight)
        nn.init.zeros_(self.delta[-1].bias)

    def forward(self, x):
        x = x.reshape(len(x), -1, 200)
        raw = torch.fft.rfft(x.contiguous(), norm="ortho")
        window = torch.fft.rfft(
            x.flatten(1).unfold(1, 400, 200) * self.win, norm="ortho"
        )[:, :, ::2]
        a = raw.unfold(1, 6, 1)
        b = window.unfold(1, 5, 1)
        f0 = (a[:, :, :, -1].abs() + 1e-6).log()
        f1 = (b[:, :, :, -1].abs() + 1e-6).log()
        f2 = (a[:, :, :, :5].abs().mean(-1) + 1e-6).log()
        full = torch.cat([(f0 + 6) * 0.33, (f1 + 6) * 0.33, (f0 - f2).clamp(-4, 4)], -1)
        trim = self.history - self.local
        v = torch.cat([a[:, trim:], b[:, trim:]], -1)
        rms = (x.square().mean(-1).unfold(1, 6, 1).mean(-1)[:, trim:] + 1e-9).sqrt()[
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
            cond = self.globalnet(full).unflatten(-1, (101, 16))
            h = self.net[0](inp) + self.condition(cond)
            for block in self.net[1:-1]:
                h = block(h)
            out = self.net[-1](h) + self.delta(h)
        out = out.float()
        z = (
            out[:, :, :, :2]
            + out[:, :, :, 2:3] * phase[0]
            + out[:, :, :, 3:] * phase[1]
        ) * s
        return torch.fft.irfft(
            torch.view_as_complex(z[:, self.local - 6 :].contiguous()),
            n=200,
            norm="ortho",
        ).flatten(1)
