"""Prequantization FACodec features for loss computation on training crops only."""

import sys

import torch
import torch.nn.functional as F
from torch import nn

from speechpred.codec import AMPHION, WEIGHTS


class Features(nn.Module):
    def __init__(self):
        super().__init__()
        sys.path.insert(0, str(AMPHION.resolve()))
        from models.codec.ns3_codec import FACodecEncoder

        enc = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
        enc.load_state_dict(
            torch.load(
                WEIGHTS / "ns3_facodec_encoder.bin",
                map_location="cpu",
                weights_only=True,
            )
        )
        enc.eval().remove_weight_norm()
        self.layers = enc.block.requires_grad_(False)

    def forward(self, y, t):
        # A common detached normalization affects only feature comparisons.
        scale = t.detach().abs().amax(1, True).clamp_min(0.01)
        x = torch.cat([y / scale, t / scale])[:, None] * 0.85
        cost = 0.0
        for j, layer in enumerate(self.layers):
            x = layer(x)
            if j in (2, 3, 4, 6):
                a, b = x.chunk(2)
                a, b = a[:, :, 2:-2], b[:, :, 2:-2].detach()

                def descriptor(h):
                    return (
                        F.avg_pool1d(h.square(), max(1, h.shape[-1] // 24))
                        .add(1e-7)
                        .sqrt()
                    )

                u, v = descriptor(a), descriptor(b)
                cost = cost + (0.18 if j != 6 else 0.46) * (
                    (u - v).abs().mean() / v.mean().clamp_min(0.001)
                )
                if j == 6:
                    cost = cost + 0.5 * (1 - F.cosine_similarity(a, b, dim=1).mean())
        return cost


if __name__ == "__main__":
    import time

    torch.set_num_threads(2)
    for d in sys.argv[1:]:
        f = Features().to(d)
        torch.manual_seed(991)
        t = torch.randn(2, 9600, device=d) * 0.05
        y = (t + torch.randn_like(t) * 0.01).requires_grad_(True)
        print(d, "identity", f(t, t).item())
        for j in range(3):
            start = time.monotonic()
            l = f(y, t)
            g = torch.autograd.grad(l, y)[0]
            assert (
                torch.isfinite(g).all()
                and g.norm() > 0
                and all(p.grad is None for p in f.parameters())
            )
            print(j, l.item(), g.norm().item(), time.monotonic() - start)
