"""CUDA-only production stages. Test access requires a verified selection."""

import argparse
import fcntl
import shutil
from pathlib import Path


import torch

from speechpred.codec import load_codec
from speechpred.data import load_json, sha256, write_json

from .check import ARCHIVE, MANIFEST, LEGACY
from .core import ARMS
from .fit import cache, fit
from .score import KEYS, evaluate, predictors



def panel(rows, cfg):
    dev = [r for r in rows if r["split"] == "valid"]
    chosen = []
    for s in sorted({r["speaker"] for r in dev}):
        chosen += sorted(
            [r for r in dev if r["speaker"] == s and r["samples"] >= 28800],
            key=lambda r: r["pcm_sha256"],
        )[: cfg["valid_per_speaker"]]
    return chosen


def decision(root):
    validation = load_json(root / "validation.json")
    if (validation["utterances"], validation["speakers"], validation["frames"]) != (
        200,
        10,
        94295,
    ):
        raise RuntimeError("Incomplete validation panel")
    scores = validation["means"]
    # Gate the extension on validation only. No absolute claim about Bonus.
    delta = {k: scores["repair"][k] - scores["emb"][k] for k in KEYS}
    promote = delta["stoi"] > 0 and delta["pesq"] >= 0 and delta["dnsmos"] >= 0
    names = ["identity.json", "validation.json", "index.json"] + [
        k + ".pt" for k in ARMS
    ]
    return dict(
        models=list(ARMS if promote else ARMS[:2]),
        validation_delta=delta,
        hashes={n: sha256(root / n) for n in names},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["develop", "freeze", "test"])
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required for production")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg = load_json("autodl_fac/plan.json")
    rows = load_json(MANIFEST)["records"]
    assert [sum(r["split"] == s for r in rows) for s in ("train", "valid", "test")] == [
        12776,
        1206,
        651,
    ]
    root = Path("fac_results")
    root.mkdir(exist_ok=True)
    lock = (root / "active.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    files = [Path(k) for k in (ARCHIVE, MANIFEST, LEGACY, "autodl_fac/plan.json")]
    for directory, pattern in (("speechpred","*.py"), ("autodl_fac","*.py"),
                              ("artifacts/sources","*.py"), ("artifacts/weights","*")):
        files.extend(p for p in Path(directory).rglob(pattern) if p.is_file())
    fingerprint = dict(files={str(p): sha256(p) for p in files},
                       torch=str(torch.__version__), cuda=torch.version.cuda,
                       gpu=torch.cuda.get_device_name())
    if fingerprint["files"][ARCHIVE] != load_json(MANIFEST)["archive_sha256"]:
        raise RuntimeError("archive checksum mismatch")
    ident = root / "identity.json"
    if ident.exists():
        if load_json(ident) != fingerprint:
            raise RuntimeError("run identity changed; use a fresh directory")
    else:
        if args.stage != "develop":
            raise RuntimeError("run develop first")
        write_json(ident, fingerprint)
    frozen = root / "frozen.json"
    if args.stage == "freeze":
        d = decision(root)
        if frozen.exists() and d != load_json(frozen):
            raise RuntimeError("freeze mismatch")
        if not frozen.exists():
            write_json(frozen, d)
        print(d)
        return
    if args.stage == "test":
        if not frozen.exists() or load_json(frozen) != decision(root):
            raise RuntimeError("test blocked until verified freeze")
        arms = load_json(frozen)["models"]
        test = [r for r in rows if r["split"] == "test"]
        codec = load_codec("facodec", torch.device("cuda"))
        result = evaluate(
            codec, predictors(root, arms, codec.device), test, root, "test", cfg
        )
        assert result["utterances"] == 651 and result["frames"] == 374876
        return
    if frozen.exists():
        raise RuntimeError("frozen; development locked")
    codec = load_codec("facodec", torch.device("cuda"))
    required = 136
    present = sum(p.stat().st_size for p in (root / "cache").glob("*.pt"))
    if (shutil.disk_usage(root).free + present) / 2**30 < required:
        raise RuntimeError(
            f"Insufficient storage: need {required:.1f} GiB including existing shards"
        )
    cache(codec, rows, root, cfg)
    for arm in ARMS:
        fit(codec, arm, root, cfg)
    evaluate(
        codec,
        predictors(root, ARMS, codec.device),
        panel(rows, cfg),
        root,
        "validation",
        cfg,
    )
    print("Validation complete. Test remains locked.", decision(root))


if __name__ == "__main__":
    main()
