"""Frame synchronous time-frequency forecaster. Inputs end at the last observed hop."""

import torch
from torch import nn
import torch.nn.functional as F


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


def filterbank(p, y):
    n = len(p)
    assert p.shape == (n, 16000) and y.shape == (n, 200)
    u = torch.fft.rfft(y, norm="ortho")
    past = (
        torch.fft.rfft(p.reshape(n, 80, 200).contiguous(), norm="ortho").abs().square()
    )

    def smooth(v, k):
        return F.avg_pool1d(
            F.pad(v[:, None], (k // 2, k // 2), mode="replicate"), k, 1
        )[:, 0]

    blocks = past.reshape(n, 20, 4, 101).mean(2)
    noise = blocks.sort(1).values[:, 0:3].mean(1)
    floor = smooth(noise, 5) + 1.0e-10
    cur = smooth(u.abs().square(), 5)
    prev = smooth(past[:, -3:].mean(1), 5)
    snr = (0.6 * cur + 0.4 * prev) / floor
    old = prev / floor

    def apply(g):
        return torch.fft.irfft(u * smooth(g, 5), n=200, norm="ortho")

    def wiener(v, k):
        xi = (v - 1).clamp_min(0)
        return (xi / (xi + k)).sqrt()

    return apply(0.22 + 0.78 * (0.5 * wiener(old, 2) + 0.5 * wiener(snr, 2)))


class ShiftMLP(nn.Module):
    def __init__(self, h, d):
        super().__init__()
        self.d = d
        self.norm = nn.LayerNorm(h)
        self.net = nn.Sequential(nn.Linear(h, h * 2), nn.SiLU(), nn.Linear(h * 2, h))
        self.gain = nn.Parameter(torch.full((h,), 0.25))

    def forward(self, x):
        a, b = self.norm(x).chunk(2, -1)
        return (
            x
            + self.net(torch.cat([a, F.pad(b[:, : -self.d], (0, 0, self.d, 0))], -1))
            * self.gain
        )


class Global(Forecast):
    def __init__(self, w=192, depth=12, temporal=True, hidden=512):
        super().__init__(w, depth, temporal)
        self.local = self.history
        self.history = 80
        shifts = [1, 2, 4, 8, 16, 80 - self.local - 31]
        assert shifts[-1] > 0
        self.globalnet = nn.Sequential(
            nn.Linear(303, hidden),
            *[ShiftMLP(hidden, d) for d in shifts],
            nn.LayerNorm(hidden),
            nn.Linear(hidden, 101 * 16),
        )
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
        f2 = (a[:, :, :, -2].abs() + 1e-6).log()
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
            cond = self.globalnet(full)[:, trim:].unflatten(-1, (101, 16))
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


def restore(path, device):
    ck = torch.load(path, weights_only=True, map_location="cpu")
    args = ck["args"]
    params = (args["width"], args["depth"], bool(args["temporal"]))
    if "globalnet.rep.0.weight" in ck["avg"]:
        m = Memory(*params, args["hidden"])
    elif "globalnet.0.weight" in ck["avg"]:
        m = Global(*params, args["hidden"])
    else:
        m = Forecast(*params)
    m.load_state_dict(ck["avg"])
    return m.to(device).eval()


def pred(m, w, n, device):
    h = m.history
    assert h <= 80
    x = w[16000 - 200 * h : 16000 + 200 * (n - 1)].to(device)
    return torch.cat(
        [
            m(x[i * 200 : (i + h + min(n - i, 80) - 1) * 200][None]).reshape(-1, 200)
            for i in range(0, n, 80)
        ]
    ).cpu()


@torch.inference_mode()
def forecast(net, waveform, device):
    """Return consecutive nonoverlapping 200-sample forecasts. Skip the first second."""
    history = waveform.unfold(0, 16000, 200)[:-1]
    y = pred(net, waveform, len(history), device)
    return filterbank(history, y).clamp(-1, 1)


@torch.inference_mode()
def next_hop(net, past, device):
    if past.ndim != 1 or len(past) < 16000:
        raise ValueError("Provide at least one second of past speech")
    p = past[-16000:][None]
    return filterbank(p, net(p[:, -200 * net.history :].to(device)).cpu()).clamp(-1, 1)[
        0
    ]
