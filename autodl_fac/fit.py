"""A shared, reusable cache. Each example predicts exactly one unseen hop."""

import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import numpy as np
import torch

from speechpred.data import load_json, read_audio, sha256, write_json

from .check import ARCHIVE
from .core import HOP, PAST, Predictor, history, labels, objective, quant


def save(path, obj):
    temp = path.with_suffix(".tmp")
    torch.save(obj, temp)
    temp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def samples(rows, z, count, seed):
    all_windows = []
    for row in rows:
        wave = read_audio(z, row["member"])
        windows = torch.from_numpy(wave).unfold(0, PAST + HOP, HOP)
        rng = np.random.default_rng([seed, int(row["pcm_sha256"][:12], 16)])
        picks = rng.choice(len(windows), min(count, len(windows)), replace=False)
        all_windows.append(windows[picks])
    return torch.cat(all_windows)


@torch.no_grad()
def extract(codec, windows, batch):
    parts = []
    for chunk in windows.split(batch):
        x = chunk.to(codec.device)
        past = x[:, :PAST]
        ids, feat, s, _ = history(codec, past)
        y = labels(codec, past, x[:, PAST:], s)
        truth, _ = quant(codec, y)
        parts.append([ids.short().cpu(), feat.cpu(), y.cpu(), truth.short().cpu()])
    return tuple(torch.cat(items) for items in zip(*parts))


def cache(codec, rows, root, cfg):
    folder = root / "cache"
    folder.mkdir(exist_ok=True)
    files = {}
    with ZipFile(ARCHIVE) as z:
        for split in ("train", "valid"):
            group = [r for r in rows if r["split"] == split]
            np.random.default_rng(cfg["seed"]).shuffle(group)
            step = cfg["utterances_per_shard"]
            for i in range(0, len(group), step):
                path = folder / f"{split}-{i:05d}.pt"
                proof = path.with_suffix(".json")
                if not proof.exists():
                    windows = samples(
                        group[i : i + step],
                        z,
                        cfg[split + "_per_utterance"],
                        cfg["seed"],
                    )
                    save(path, extract(codec, windows, cfg["encode_batch"]))
                    write_json(proof, dict(sha=sha256(path), n=len(windows)))
                info = load_json(proof)
                if info["sha"] != sha256(path):
                    raise ValueError("damaged shard " + str(path))
                files[path.name] = info
                if i % (10 * step) == 0:
                    print("cached", split, i, len(group), flush=True)
    write_json(root / "index.json", files)


def prefetch(root, names):
    # Overlap the next sequential SSD read with training on the current shard.
    with ThreadPoolExecutor(max_workers=1) as pool:
        work = pool.submit(load, root / "cache" / names[0])
        for name in names[1:]:
            data = work.result()
            work = pool.submit(load, root / "cache" / name)
            yield data
        yield work.result()


def stream(root, split, epoch, cfg):
    rng = np.random.default_rng(cfg["seed"] + epoch)
    index = load_json(root / "index.json")
    names = [name for name in index if name.startswith(split + "-")]
    rng.shuffle(names)
    for data in prefetch(root, names):
        for ix in torch.randperm(
            len(data[0]),
            generator=torch.Generator().manual_seed(int(rng.integers(2**31))),
        ).split(cfg["train_batch"]):
            yield tuple(t.index_select(0, ix) for t in data)


def fit(codec, arm, root, cfg):
    path = root / (arm + ".pt")
    torch.manual_seed(cfg["seed"])
    model = Predictor(arm).to(codec.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, factor=0.5, patience=2, threshold_mode="abs", threshold=cfg["min_delta"]
    )
    log, best, best_state, at = [], float("inf"), None, 0
    if path.exists():
        state = load(path)
        if state["done"]:
            return
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        log, best, best_state, at = (state[k] for k in ("log", "best", "weights", "at"))
    for epoch in range(len(log) + 1, cfg["epochs"] + 1):
        torch.manual_seed(cfg["seed"] + epoch)
        start = time.monotonic()
        record = dict(epoch=epoch, lr=opt.param_groups[0]["lr"])
        for split in ("train", "valid"):
            training = split == "train"
            model.train(training)
            total = torch.zeros((), device=codec.device)
            count = 0
            for batch in stream(root, split, epoch if training else 0, cfg):
                data = tuple(t.to(codec.device) for t in batch)
                with torch.set_grad_enabled(training):
                    loss = objective(model, codec, data, cfg["amp"] and training)
                    if training:
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), cfg["clip"], error_if_nonfinite=True
                        )
                        opt.step()
                total += loss.detach() * len(data[0])
                count += len(data[0])
            record[split] = total.item() / count
            if not np.isfinite(record[split]):
                raise ValueError("nonfinite loss")
        val = record["valid"]
        sched.step(val)
        if val < best - cfg["min_delta"]:
            best, at = val, epoch
            best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
        record["seconds"] = time.monotonic() - start
        log.append(record)
        done = epoch - at >= cfg["patience"] or epoch == cfg["epochs"]
        save(
            path,
            dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                weights=best_state,
                at=at,
                best=best,
                log=log,
                done=done,
            ),
        )
        write_json(root / (arm + ".json"), dict(at=at, best=best, done=done, log=log))
        print(arm, record, flush=True)
        if done:
            return
