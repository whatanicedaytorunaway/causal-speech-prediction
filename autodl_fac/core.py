"""One prediction per observed second. No target tensor enters history()."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from speechpred.model import CodecLM

HOP, PAST, WARM = 200, 16000, 16
ARMS = ("token", "emb", "repair")


def history(codec, past, speaker=False):
    if past.ndim != 2 or past.shape[1] != PAST:
        raise ValueError("history requires exactly 16000 past samples")
    scale = past.abs().amax(1, keepdim=True).clamp_min(0.02)
    feat = codec.encoder((past / scale)[:, None])
    if speaker:
        _, ids, _, _, side = codec.decoder(feat, eval_vq=False, vq=True)
    else:
        _, ids, _, _ = codec.decoder.quantize(feat)
        side = None
    return ids.permute(1, 2, 0), feat.transpose(1, 2), scale, side


def labels(codec, past, future, scale):
    """Supervision only. Never append real audio beyond the next hop."""
    if future.shape != (len(past), HOP):
        raise ValueError("one target hop required")
    pair = torch.cat((past, future), 1)
    feat = codec.encoder((pair / scale).clamp(-1, 1)[:, None])
    # Previous boundary as it would sound with one more frame, then target.
    return feat[:, :, -2:].transpose(1, 2).contiguous()


def quant(codec, features):
    """Use all six frozen Amphion STE projections, preserving their gradients."""
    x = features.transpose(1, 2)
    p, c, r = codec.decoder.quantizer
    a, i, _, za = p(x)
    b, j, _, zb = c(x)
    _, k, _, zc = r(x - (a + b).detach())
    return torch.cat((i, j, k)).permute(1, 2, 0), torch.cat((za, zb, zc))


class Predictor(CodecLM):
    def __init__(self, arm):
        super().__init__(6, 1024, 256, 8, 4, 4, 0.1, 80, 128)
        self.arm = arm
        if arm != "token":
            self.acoustic = nn.Linear(256, 256)
            self.heads = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 256))
            if arm == "repair":
                self.boundary = nn.Linear(256, 256)

    def forward(self, ids, feat):
        if self.arm == "token":
            return super().forward(ids, last_only=True)
        h = self.tokens(ids + self.offsets).sum(-2) / math.sqrt(6)
        h = self.blocks(h + self.acoustic(feat) + self.position)[:, -1:]
        out = self.heads(h)
        if self.arm == "repair":
            # Auxiliary branch estimates a correction from past only.
            prev = feat[:, -1:] + self.boundary(self.heads[0](h))
            out = torch.cat((prev, out), 1)
        return out


def objective(model, codec, batch, amp=False):
    ids, feat, targets, truth = batch
    with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
        pred = model(ids.long(), feat)
    pred = pred.float()
    if model.arm == "token":
        return F.cross_entropy(pred.reshape(-1, 1024), truth[:, -1:].long().reshape(-1))
    targets = targets[:, -pred.shape[1] :]
    _, z_hat = quant(codec, pred)
    with torch.no_grad():
        _, z = quant(codec, targets)
    pre = (pred - targets).abs().mean((0, 2))
    post = (z_hat - z).abs().mean((0, 1, 2))
    losses = pre + 0.2 * post
    return losses[-1] if model.arm == "emb" else losses[-1] + 0.5 * losses[0]


def forecast(codec, models, ids, feat):
    """Return full warm-up + predicted hop; no reference or Oracle available."""
    warm = ids[:, -WARM:]

    def append(y):
        return torch.cat((warm, y), 1)

    out = {"repeat": append(ids[:, -1:])}
    for name, model in models.items():
        if name == "legacy":
            out[name] = append(model.generate(ids, 1))
        elif name == "token":
            out[name] = append(model(ids, feat).argmax(-1))
        else:
            codes, _ = quant(codec, model(ids, feat))
            out[name] = append(codes[:, -1:])
            if name == "repair":
                out["aux_only"] = out[name]
                out[name] = torch.cat((warm[:, :-1], codes), 1)
    return out


def render(codec, codes, side, scale):
    wave = codec._decode(codes, side)[:, 0]
    if wave.shape[1] != (WARM + 1) * HOP:
        raise RuntimeError("decoder length mismatch")
    return (wave[:, -HOP:] * scale).clamp(-1, 1)
