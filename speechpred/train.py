"""Masked next-ID loss, validation selection, and checkpointed training."""

import json
import math
import os
import random
import resource
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from speechpred.cache import TokenSplit
from speechpred.codec import sync
from speechpred.data import load_json, sha256, write_json
from speechpred.model import CodecLM


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state(device):
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda":
        state["device"] = torch.cuda.get_rng_state(device)
    if device.type == "mps":
        state["device"] = torch.mps.get_rng_state()
    return state


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"])
    if device.type == "cuda" and "device" in state:
        torch.cuda.set_rng_state(state["device"], device)
    if device.type == "mps" and "device" in state:
        torch.mps.set_rng_state(state["device"])


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2 ** (20 if sys.platform == "darwin" else 10))


def append_record(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
    print(json.dumps(record, allow_nan=False), flush=True)


def atomic_checkpoint(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def windows(offsets, context, rng=None):
    """Cover every next-frame pair once. Randomize training cut points each epoch."""
    bounds = []
    for start, stop in zip(offsets, offsets[1:]):
        if stop - start < 2:
            continue
        shift = rng.integers(context) if rng is not None else 0
        first = min(start + (shift or context), stop - 1)
        bounds.append((start, first + 1))
        bounds.extend((left, min(left + context + 1, stop))
                      for left in range(first, stop - 1, context))
    if rng is not None:
        rng.shuffle(bounds)
    return bounds


def batch_tokens(bank, bounds, context, device):
    batch = np.zeros((len(bounds), context + 1, bank.shape[1]), dtype=np.int64)
    keep = np.zeros((len(bounds), context), dtype=bool)
    for i, (a, b) in enumerate(bounds):
        batch[i, :b - a] = bank[a:b]
        keep[i, :b - a - 1] = True
    x = torch.from_numpy(batch[:, :-1]).to(device)
    labels = np.where(keep[:, :, None], batch[:, 1:], -100)
    return x, torch.from_numpy(labels).to(device), int(keep.sum()) * bank.shape[1]


def scores(model, inputs, labels, *, last_only=False):
    logits = model(inputs, last_only=last_only)
    if last_only:
        labels = labels[:, -1:]
    loss = F.cross_entropy(logits.flatten(0, 2).float(), labels.flatten(),
                           ignore_index=-100, reduction="sum")
    correct = ((logits.detach().argmax(dim=-1) == labels) & (labels != -100)).sum()
    return loss, correct


@torch.inference_mode()
def validate(model, valid, context, batch_size, device, amp_dtype):
    model.eval()
    total_loss, total_correct, n_tokens = 0.0, 0, 0
    bounds = windows(valid.offsets, context)
    if not bounds:
        raise ValueError("validation cache is empty")
    for start in range(0, len(bounds), batch_size):
        x, y, n = batch_tokens(valid.tokens, bounds[start:start + batch_size], context, device)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            loss, correct = scores(model, x, y)
        total_loss += float(loss)
        total_correct += int(correct)
        n_tokens += n
    return total_loss / n_tokens, total_correct / n_tokens


def initialize_continuation(source, run_dir, identity):
    saved = torch.load(source / "last.pt", map_location="cpu", weights_only=True)
    previous = deepcopy(saved["identity"])
    previous.pop("continued_from", None)
    old_epochs = previous["config"]["train"]["epochs"]
    new_epochs = identity["config"]["train"]["epochs"]
    previous["config"]["train"]["epochs"] = new_epochs
    if previous != {key: value for key, value in identity.items() if key != "continued_from"}:
        raise ValueError("continuation may change only the epoch limit")
    state = saved["train_state"]
    if new_epochs <= old_epochs or not state["finished"] or state["next_batch"] != 0:
        raise ValueError("continuation requires a completed source and a larger epoch limit")
    history = load_json(source / "history.json")
    if len(history) != state["epoch"] - 1 or history[-1]["global_step"] != state["global_step"]:
        raise ValueError("source history does not match the continuation checkpoint")
    best = torch.load(source / "best.pt", map_location="cpu", weights_only=True)
    if best["identity"] != saved["identity"] or best["val_loss"] != state["best"]:
        raise ValueError("source best checkpoint does not match the source training state")
    write_json(run_dir / "history.json", history)
    atomic_checkpoint(run_dir / "best.pt", {**best, "identity": identity})
    atomic_checkpoint(run_dir / "last.pt", {**saved, "identity": identity,
                                             "train_state": {**state, "finished": False}})


def train(codec, cache, config, run_dir, device, *, continue_from=None):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = config["train"]
    seed_everything(cfg["seed"])
    train_set = TokenSplit(cache, codec, "train")
    valid_set = TokenSplit(cache, codec, "valid")
    if train_set.source() != valid_set.source():
        raise ValueError("training and validation token caches have different source or codec metadata")
    meta = train_set.metadata
    frames_per_second = meta["native_sample_rate"] / meta["hop"]
    context = round(cfg["context_ms"] * frames_per_second / 1000)
    model_cfg = {**config["model"], "max_context": context,
                 "codebooks": meta["codebooks"], "vocab_size": meta["vocab_size"]}
    identity = {"codec": codec, "config": config, "model_args": model_cfg, "device": str(device),
                "torch": str(torch.__version__),
                "archive_sha256": meta["archive_sha256"], "weights_sha256": meta["weights_sha256"],
                "cache_metadata_sha256": {split: sha256(data.path) for split, data in
                                          [("train", train_set), ("valid", valid_set)]}}
    checkpoint = run_dir / "last.pt"
    if continue_from is not None:
        source = Path(continue_from).resolve()
        if source == run_dir.resolve():
            raise ValueError("continuation must use a separate output directory")
        identity["continued_from"] = {
            "directory": str(source),
            "sha256": {name: sha256(source / name) for name in ("last.pt", "best.pt", "history.json")},
        }
    info_path = run_dir / "config.json"
    if info_path.exists() and load_json(info_path) != identity:
        raise ValueError(f"resume configuration or data changed: {info_path}")
    write_json(info_path, identity)
    if continue_from is not None and not checkpoint.exists():
        initialize_continuation(source, run_dir, identity)

    amp_dtype = {"float32": None, "bfloat16": torch.bfloat16, "float16": torch.float16}[cfg["dtype"]]
    if amp_dtype == torch.float16 and device.type != "cuda":
        raise ValueError("float16 gradient scaling is supported only on CUDA")
    model = CodecLM(**model_cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=cfg["plateau_patience"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)
    state = {
        "epoch": 1, "next_batch": 0, "epoch_loss": 0.0, "epoch_correct": 0,
        "epoch_tokens": 0, "epoch_seconds": 0.0, "best": float("inf"),
        "bad_epochs": 0, "global_step": 0, "finished": False,
    }
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity:
            raise ValueError("checkpoint identity mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        restore_rng(saved["rng"], device)
        state = saved["train_state"]

    def save():
        atomic_checkpoint(checkpoint, {"identity": identity, "model": model.state_dict(),
                          "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                          "scaler": scaler.state_dict(), "rng": rng_state(device), "train_state": state})

    history_path = run_dir / "history.json"
    history = load_json(history_path) if history_path.exists() else []
    # If interrupted between writing history and last.pt, redo only that epoch.
    history = [row for row in history if row["epoch"] < state["epoch"]]
    parameters = sum(p.numel() for p in model.parameters())
    print(f"{codec}: {parameters:,} parameters, {context} context frames, device {device}", flush=True)
    if state["finished"]:
        print(f"training already completed: {run_dir}", flush=True)
        return
    while state["epoch"] <= cfg["epochs"]:
        epoch = state["epoch"]
        rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"], epoch]))
        bounds = windows(train_set.offsets, context, rng)
        batch_size = cfg["batch_size"]
        n_batches = math.ceil(len(bounds) / batch_size)
        if not n_batches:
            raise ValueError("training cache is empty")
        model.train()
        last_logged = time.monotonic()
        for bid in range(state["next_batch"], n_batches):
            lo = bid * batch_size
            x, y, n = batch_tokens(train_set.tokens, bounds[lo:lo + batch_size], context, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss, correct = scores(model, x, y)
            scaler.scale(loss / n).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"], error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            batch_loss, batch_correct = float(loss.detach()), int(correct)
            if not math.isfinite(batch_loss):
                raise FloatingPointError("non-finite training loss")
            state["epoch_loss"] += batch_loss
            state["epoch_correct"] += batch_correct
            state["epoch_tokens"] += n
            state["next_batch"] = bid + 1
            state["global_step"] += 1
            if state["global_step"] % cfg["checkpoint_every"] == 0 or bid + 1 == n_batches:
                sync(device)
                now = time.monotonic()
                state["epoch_seconds"] += now - last_logged
                last_logged = now
                save()
                append_record(run_dir / "steps.jsonl", {
                    "epoch": epoch, "batch": bid + 1, "batches": n_batches,
                    "step": state["global_step"], "train_loss": state["epoch_loss"] / state["epoch_tokens"],
                    "epoch_train_seconds": state["epoch_seconds"], "rss_mib": peak_rss_mib(),
                })

        val_start = time.monotonic()
        val_loss, val_accuracy = validate(model, valid_set, context, batch_size, device, amp_dtype)
        if not math.isfinite(val_loss):
            raise FloatingPointError("non-finite validation loss")
        record = {
            "epoch": epoch, "global_step": state["global_step"],
            "train_loss": state["epoch_loss"] / state["epoch_tokens"],
            "train_accuracy": state["epoch_correct"] / state["epoch_tokens"],
            "val_loss": val_loss, "val_accuracy": val_accuracy, "lr": optimizer.param_groups[0]["lr"],
            "train_seconds": state["epoch_seconds"], "validation_seconds": time.monotonic() - val_start,
            "train_tokens": state["epoch_tokens"], "rss_mib": peak_rss_mib(),
        }
        scheduler.step(val_loss)
        if val_loss < state["best"]:
            atomic_checkpoint(run_dir / "best.pt", {
                "identity": identity, "model": model.state_dict(), "epoch": epoch,
                "val_loss": val_loss, "parameters": parameters,
            })
            state.update(best=val_loss, bad_epochs=0)
        else:
            state["bad_epochs"] += 1
        history.append(record)
        write_json(history_path, history)
        state.update(epoch=epoch + 1, next_batch=0, epoch_loss=0.0, epoch_correct=0,
                     epoch_tokens=0, epoch_seconds=0.0)
        state["finished"] = epoch == cfg["epochs"] or (
            epoch >= cfg["min_epochs"] and state["bad_epochs"] >= cfg["early_stop_patience"]
        )
        save()
        append_record(run_dir / "epochs.jsonl", record)
        if state["finished"]:
            break
    print(f"training completed: {run_dir}", flush=True)


def load_model(checkpoint, device):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "train_state" in saved:
        state = saved["train_state"]
        if not state["finished"] or state["next_batch"] != 0:
            raise ValueError("evaluation of last.pt requires completed training")
        saved["epoch"] = state["epoch"] - 1
    model = CodecLM(**saved["identity"]["model_args"]).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), saved
