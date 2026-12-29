"""Command-line tools for data preparation, training, prediction, and scoring."""

import argparse
import fcntl
import os
import tomllib
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "4")
os.environ.setdefault("MPLCONFIGDIR", str(Path(".local-cache/matplotlib").resolve()))
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(".local-cache/numba").resolve()))

import torch

from speechpred.cache import cache_tokens
from speechpred.codec import SPECS, device_for
from speechpred.data import load_json, preprocess
from speechpred.evaluate import evaluate
from speechpred.predict import predict_file
from speechpred.train import train


def codec_argument(parser):
    parser.add_argument("codec", choices=SPECS)
    parser.add_argument("--device", default="auto")


def archive_arguments(parser):
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)


@contextmanager
def lock(directory, *, wait=False):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not wait:
                raise SystemExit(f"Another command is using {directory}") from None
            print(f"Waiting for the existing evaluation to release {directory}", flush=True)
            fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    manifest = commands.add_parser("preprocess")
    archive_arguments(manifest)

    cache = commands.add_parser("cache")
    codec_argument(cache)
    archive_arguments(cache)
    cache.add_argument("--cache", type=Path, required=True)
    cache.add_argument("--batch-size", type=int, default=12)
    cache.add_argument("--max-samples", type=int, default=1_000_000)

    training = commands.add_parser("train")
    codec_argument(training)
    training.add_argument("--cache", type=Path, required=True)
    training.add_argument("--config", type=Path, required=True)
    training.add_argument("--output", type=Path, required=True)
    training.add_argument("--continue-from", type=Path, help="completed training directory for an epoch extension")

    scoring = commands.add_parser("evaluate")
    codec_argument(scoring)
    archive_arguments(scoring)
    scoring.add_argument("--model-device", default="auto")
    scoring.add_argument("--config", type=Path, required=True)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.add_argument("--checkpoint", type=Path, required=True)
    scoring.add_argument("--protocol", choices=("block", "native"), default="block")
    scoring.add_argument("--facodec-native-reference", action="store_true",
                         help="use the FACodec block evaluator's full-window execution path for native scoring")
    scoring.add_argument("--split", choices=("valid", "test"), default="test")
    scoring.add_argument("--limit", type=int)
    scoring.add_argument("--id", action="append")
    predict = commands.add_parser("predict")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path, required=True)
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--frames", type=int, required=True)
    predict.add_argument("--device", default="auto")
    predict.add_argument("--model-device", default="auto")
    args = parser.parse_args()

    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    if args.command == "predict":
        predict_file(args.input, args.checkpoint, args.output, args.frames,
                     device_for(args.device), device_for(args.model_device))
        return
    if args.command == "preprocess":
        with lock(args.manifest.parent):
            preprocess(args.archive, args.manifest)
        return
    if args.command == "cache":
        with lock(args.cache / args.codec):
            cache_tokens(args.codec, args.archive, load_json(args.manifest), args.cache,
                         device_for(args.device), args.batch_size, args.max_samples)
        return
    with args.config.open("rb") as stream:
        config = tomllib.load(stream)
    with lock(args.output, wait=args.command == "evaluate"):
        if args.command == "train":
            train(args.codec, args.cache, config, args.output, device_for(args.device),
                  continue_from=args.continue_from)
        else:
            evaluate(args.codec, args.archive, load_json(args.manifest), config, args.checkpoint,
                     args.output, device_for(args.device), device_for(args.model_device),
                     args.protocol, args.limit, args.split, args.id,
                     facodec_native_reference=args.facodec_native_reference)


if __name__ == "__main__":
    main()
