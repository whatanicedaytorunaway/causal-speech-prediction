import argparse
import copy
import os
import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from torch import nn

from speechpred.data import read_audio
from waveform.training.data import ZIP, panel, training_records
from waveform.training.losses.background import auxiliary
from waveform.training.losses.modulation import Modulation
from waveform.training.losses.perceptual import PerceptualLoss
from waveform.training.models.attention import Memory
from waveform.training.models.discriminators import ComplexDisc, Period
from waveform.training.models.spectral_critic import Critic


def fit(a):
    train = training_records()
    torch.manual_seed(a.seed)
    torch.set_num_threads(3)
    dev = a.device
    t0 = time.monotonic()
    model = Memory(a.width, a.depth, bool(a.temporal), a.hidden).to(dev)
    if a.init:
        base = torch.load(a.init, map_location="cpu", weights_only=True)["avg"]
        result = model.load_state_dict(base, strict=False)
        assert not result.unexpected_keys
        assert all(
            k.startswith(("globalnet.", "condition.", "delta."))
            for k in result.missing_keys
        )

        print(
            "trainable", sum(p.numel() for p in model.parameters() if p.requires_grad)
        )
    ema = copy.deepcopy(model).requires_grad_(False)
    obj = PerceptualLoss(a.bark, a.elc, proxy_weight=1.60)
    if dev == "mps":
        obj.bands = obj.bands.to(dev)
        obj.hann = obj.hann.to(dev)
        obj.bank = obj.bank.to(dev)
    else:
        obj = obj.to(dev)
    ds = nn.ModuleList(
        [
            Critic(120),
            Critic(400),
            ComplexDisc(800),
            Period(3),
            Period(7),
            Period(11),
            Modulation(),
        ]
        if a.gan
        else []
    ).to(dev)
    opt = torch.optim.AdamW(
        [
            dict(params=model.net.parameters(), lr=a.lr * 0.20),
            dict(
                params=[
                    p for k, p in model.named_parameters() if not k.startswith("net.")
                ]
            ),
        ],
        lr=a.lr,
        betas=(0.9, 0.98),
        fused=dev == "cuda",
    )
    if a.gan:
        dop = torch.optim.AdamW(ds.parameters(), lr=0.0002, betas=(0.8, 0.99))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=0.018 * a.lr)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=a.resume)
    args = vars(a).copy()
    args.pop("resume")
    states = dict(model=model, avg=ema, opt=opt, sch=sch)
    if a.gan:
        states.update(ds=ds, dop=dop)
    first = 1
    if a.resume:
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        assert state["args"] == args
        for k, m in states.items():
            m.load_state_dict(state[k])
        first = state["step"] + 1
    print(
        args,
        "params",
        sum(p.numel() for p in model.parameters()),
        "history",
        model.history,
    )
    length = 200 * (model.history + a.frames)

    def pool(rows, z):
        ns = np.array([max(length, r["samples"]) for r in rows])
        assert min(ns) >= length
        raw = np.empty(ns.sum(), dtype=np.float32)
        starts = ns.cumsum() - ns
        for r, i, n in zip(rows, starts, ns):
            raw[i : i + n] = np.pad(read_audio(z, r["member"]), (n - r["samples"], 0))
        return torch.from_numpy(raw).to(dev), starts, ns - length + 1

    def batch(pool, ids, rng):
        wave, start, n = pool
        i = torch.as_tensor(start[ids] + rng.integers(n[ids]), device=dev)
        block = wave[i[:, None] + torch.arange(length, device=dev)]
        return block[:, :-200], block[:, -200 * a.frames :]

    assert a.n == len(train) == 12776
    rows = train
    with ZipFile(ZIP) as z:
        vx, vt = batch(pool(panel("dev"), z), np.arange(40), np.random.default_rng(887))
        data = pool(rows, z)
    print("loaded", len(rows), len(data[0]), time.monotonic() - t0)
    rng = np.random.default_rng(a.seed)
    ids = np.concatenate(
        [rng.permutation(len(rows)) for _ in range(1 + a.steps * a.bs // len(rows))]
    )
    for i in range(first, a.steps + 1):
        x, t = batch(
            data, ids[(i - 1) * a.bs : i * a.bs], np.random.default_rng(a.seed + i)
        )
        opt.zero_grad(set_to_none=True)
        y = model(x)
        l, el = obj(y, t)
        if a.gan:
            # Use extra unpaired references only for the discriminator update.
            rng = np.random.default_rng(290000 + i)
            _, r = batch(data, rng.integers(len(rows), size=8 * a.bs), rng)
            power20 = r.reshape(8 * a.bs, -1, 400).square().mean(-1)
            bands = power20.sort(-1).values
            contrast = (bands[:, -4:].mean(1) + 1e-9) / (bands[:, :4].mean(1) + 1e-9)
            active = (power20 > power20.mean(1, True) * 0.25).float().mean(1)
            merit = (
                contrast.log().clamp_max(10) + 2 * active - 10 * (active < 0.16).float()
            )
            high = r[merit.topk(a.bs).indices]
            ref = high / high.square().mean(1, True).clamp_min(1e-7).sqrt()
            pair = torch.cat([auxiliary(t), y]) / t.square().mean(1, True).clamp_min(
                1e-7
            ).sqrt().repeat(2, 1)
            ds.requires_grad_(True)
            dop.zero_grad(set_to_none=True)
            dl = 0
            for d in ds:
                real, fake, extra = d(torch.cat([pair.detach(), ref]))[1].chunk(3)
                dl = (
                    dl
                    + (
                        0.60 * (real - 1).square()
                        + 0.40 * (extra - 1).square()
                        + fake.square()
                    ).mean()
                )
            dl.backward()
            torch.nn.utils.clip_grad_norm_(ds.parameters(), 5)
            dop.step()
            ds.requires_grad_(False)
            adv = 0
            for d in ds:
                feats, logits = d(pair)
                adv = adv + (logits[a.bs :] - 1).square().mean()
                for f in feats:
                    adv = adv + 0.3 * (f[: a.bs] - f[a.bs :]).abs().mean()

            # Match the within-hop power and derivative profile in expectation.
            def power(v):
                return (v.reshape(-1, 200).square().mean(0) + 1e-5).sqrt()

            def diff(v):
                return v.diff(dim=1)[:, 199:]

            r, f = pair.chunk(2)
            l = (
                l
                + 0.25 * (power(r) - power(f)).square().mean()
                + 0.35 * (power(diff(r)) - power(diff(f))).square().mean()
            )
            l = l + a.gan * min(1.0, i / 500) * adv
        l.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(
                list(ema.parameters()), list(model.parameters()), 0.025
            )
            if (
                i in (1, 20, 100)
                or i % 250 == 0
                or i == a.steps
                or i % a.every == 0
                or i % 1024 == 0
            ):
                val = (
                    torch.stack(
                        [
                            torch.stack(obj(ema(u), v))
                            for u, v in zip(vx.split(8), vt.split(8))
                        ]
                    )
                    .mean(0)
                    .tolist()
                )
                assert np.isfinite(val).all()
                print(
                    i,
                    round(time.monotonic() - t0, 2),
                    l.item(),
                    norm.item(),
                    val,
                    merit.max().item(),
                    flush=True,
                )
                if i % a.every == 0 or i == a.steps or i == 100 or i % 1024 == 0:
                    rec = dict(args=args, step=i, val=val, avg=ema.state_dict())
                    if i % a.every == 0 or i == a.steps:
                        torch.save(rec, out / "avg.tmp")
                        os.replace(out / "avg.tmp", out / f"{i}.pt")
                    rec.update({k: m.state_dict() for k, m in states.items()})
                    torch.save(rec, out / "next.tmp")
                    os.replace(out / "next.tmp", out / "last.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    for k, v in dict(
        device="cuda",
        width=192,
        hidden=768,
        depth=12,
        temporal=1,
        frames=32,
        bs=12,
        n=12776,
        steps=24000,
        every=3000,
        lr=0.00065,
        bark=1.4,
        elc=0.6,
        gan=0.0,
        seed=7251,
        init="",
    ).items():
        p.add_argument("--" + k, default=v, type=type(v))
    p.add_argument("--resume", action="store_true")
    fit(p.parse_args())
