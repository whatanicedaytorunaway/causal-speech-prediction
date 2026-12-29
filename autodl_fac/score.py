"""Native FACodec evaluation. Oracle signals stay outside the predictor."""

from time import monotonic
from zipfile import ZipFile

import numpy as np
import torch

from speechpred.data import load_json, read_audio, write_json
from speechpred.evaluate import full_oracle
from speechpred.metrics import Metrics
from speechpred.train import load_model

from .check import ARCHIVE, LEGACY
from .core import HOP, PAST, WARM, Predictor, forecast, history, labels, quant, render
from .fit import load

KEYS = ("stoi", "pesq", "dnsmos")


def predictors(root, arms, device):
    models = {"legacy": load_model(LEGACY, device)[0]}
    for arm in arms:
        state = load(root / (arm + ".pt"))
        if not state["done"]:
            raise RuntimeError("training incomplete")
        net = Predictor(arm)
        net.load_state_dict(state["weights"])
        models[arm] = net.to(device).eval()
    return models


@torch.inference_mode()
def predict(codec, models, wave, batch):
    windows = torch.tensor(wave, device=codec.device).unfold(0, PAST + HOP, HOP)
    waves = {}
    for x in windows.split(batch):
        past = x[:, :PAST]
        ids, feat, scale, side = history(codec, past, True)
        codes = forecast(codec, models, ids, feat)
        gold, _ = quant(codec, labels(codec, past, x[:, PAST:], scale))
        codes["local_oracle"] = torch.cat((ids[:, -WARM:], gold[:, -1:]), 1)
        # Changes just the last warm-up ID using privileged target information.
        codes["repair_oracle"] = torch.cat((ids[:, -WARM:-1], gold), 1)
        for name, seq in codes.items():
            waves.setdefault(name, []).append(render(codec, seq, side, scale).flatten())
    ref = wave[PAST : PAST + HOP * len(windows)]
    out = {k: torch.cat(v).cpu().numpy() for k, v in waves.items()}
    out["full_oracle"] = full_oracle(codec, wave, PAST, len(ref)).clip(-1, 1)
    return ref, out


def summarize(records):
    names = records[0]["scores"].keys()
    speakers = np.array([r["speaker"] for r in records])
    groups = np.unique(speakers)
    rng = np.random.default_rng(1443)
    counts = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), 4000)
    weights = counts @ (groups[:, None] == speakers).astype(float)
    weights /= weights.sum(axis=1, keepdims=True)
    a = {
        name: np.array([[r["scores"][name][k] for k in KEYS] for r in records])
        for name in names
    }
    stats = {
        name: dict(zip(KEYS, values.mean(0).tolist())) for name, values in a.items()
    }
    pairs = {}
    for name, base in [
        ("token", "legacy"),
        ("emb", "token"),
        ("repair", "emb"),
        ("repair", "aux_only"),
        ("repair_oracle", "local_oracle"),
        ("full_oracle", "local_oracle"),
    ] + [(k, "repeat") for k in ("legacy", "token", "emb", "repair")]:
        if name in a and base in a:
            d = a[name] - a[base]
            ci = np.quantile(weights @ d, [0.025, 0.975], axis=0)
            pairs[name + " minus " + base] = dict(
                zip(KEYS, np.vstack((d.mean(0), ci)).T.tolist())
            )
    return dict(
        utterances=len(records),
        speakers=len(groups),
        frames=sum(r["frames"] for r in records),
        means=stats,
        delta_low_high=pairs,
    )


def evaluate(codec, models, rows, root, stage, cfg):
    directory = root / stage
    directory.mkdir(exist_ok=True)
    metric = Metrics("artifacts/weights")
    records = []
    with ZipFile(ARCHIVE) as z:
        for row in rows:
            path = directory / (row["id"] + ".json")
            if not path.exists():
                start = monotonic()
                wave = read_audio(z, row["member"])
                ref, out = predict(codec, models, wave, cfg["evaluate_batch"])
                elapsed = monotonic() - start
                scores = {k: metric(ref, p) for k, p in out.items()}
                write_json(
                    path,
                    dict(
                        id=row["id"],
                        speaker=row["speaker"],
                        frames=len(ref) // HOP,
                        gpu_path_s=elapsed,
                        seconds=monotonic() - start,
                        scores=scores,
                    ),
                )
            item = load_json(path)
            if item["id"] != row["id"] or item["frames"] != row["samples"] // HOP - 80:
                raise ValueError("invalid evaluation record")
            records.append(item)
            if len(records) % 10 == 0:
                print(stage, len(records), len(rows), flush=True)
    stats = summarize(records)
    write_json(root / (stage + ".json"), stats)
    print(stage, stats["means"], flush=True)
    return stats
