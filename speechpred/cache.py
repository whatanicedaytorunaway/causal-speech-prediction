"""A compact, resumable, manifest-bound cache of native codec IDs."""

import time
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from speechpred.codec import VOCAB_SIZE, load_codec, weights_for
from speechpred.data import SAMPLE_RATE, load_json, normalized, sha256, verify_archive, write_json


def cache_tokens(name, archive_path, manifest, root, device, batch_size, max_samples):
    verify_archive(archive_path, manifest)
    root = Path(root) / name
    root.mkdir(parents=True, exist_ok=True)
    codec = load_codec(name, device)
    identity = {
        "archive_sha256": manifest["archive_sha256"],
        "weights_sha256": {file: sha256(Path("artifacts/weights") / file) for file in weights_for(name)},
        "native_sample_rate": codec.spec.sample_rate, "hop": codec.spec.hop,
        "codebooks": codec.spec.codebooks, "vocab_size": VOCAB_SIZE,
        "normalization": "utterance_peak", "pad_policy": "nearest_200ms_ceiling", "version": 1,
    }
    bucket = SAMPLE_RATE // 5
    t0 = time.monotonic()
    with ZipFile(archive_path) as archive:
        for split in ("train", "valid", "test"):
            rows = [row for row in manifest["records"] if row["split"] == split]
            # Bucket by shared 200 ms durations for efficient equal-length codec batches.
            rows.sort(key=lambda row: (row["samples"] // bucket, row["id"]))
            offsets = [0]
            for row in rows:
                offsets.append(offsets[-1] + codec.spec.frame_count(row["samples"]))
            metadata = {
                **identity, "split": split, "offsets": offsets, "ids": [row["id"] for row in rows],
            }
            spec_path = root / f"{split}.json"
            tokens_path = root / f"{split}.npy"
            state_path = root / f"{split}.state.json"
            shape = (offsets[-1], codec.spec.codebooks)
            if state_path.exists():
                if load_json(spec_path) != metadata:
                    raise ValueError(f"existing cache incompatible with manifest/codec: {root}/{split}")
                bank = np.lib.format.open_memmap(tokens_path, mode="r+")
                if bank.shape != shape or bank.dtype != np.uint16:
                    raise ValueError(f"invalid packed cache: {tokens_path}")
                state = load_json(state_path)
                start = state["completed"]
                elapsed = state["compute_seconds"]
            else:
                bank = np.lib.format.open_memmap(tokens_path, mode="w+", dtype=np.uint16, shape=shape)
                write_json(spec_path, metadata)
                start, elapsed = 0, 0.0

            print(f"cache {name}/{split}: {start}/{len(rows)} utterances", flush=True)
            cursor = start
            while cursor < len(rows):
                begin = time.monotonic()
                length = ((rows[cursor]["samples"] + bucket - 1) // bucket) * bucket
                max_batch = max(1, min(batch_size, max_samples // length))
                stop = cursor + 1
                while stop < min(cursor + max_batch, len(rows)) and rows[stop]["samples"] <= length:
                    stop += 1
                audio = np.zeros((stop - cursor, length), dtype=np.float32)
                for i, row in enumerate(rows[cursor:stop]):
                    wave = normalized(archive, row)
                    audio[i, :len(wave)] = wave
                ids, _ = codec.encode(audio)
                ids = ids.cpu().numpy()
                if ids.min() < 0 or ids.max() >= VOCAB_SIZE:
                    raise ValueError("codec emitted IDs outside its vocabulary")
                for i in range(cursor, stop):
                    a, b = offsets[i:i + 2]
                    bank[a:b] = ids[i - cursor, :b - a]
                bank.flush()
                elapsed += time.monotonic() - begin
                write_json(state_path, {"completed": stop, "compute_seconds": elapsed})
                if cursor // 200 != stop // 200 or stop == len(rows):
                    print(f"cache {name}/{split}: {stop}/{len(rows)} | {elapsed:.1f}s", flush=True)
                cursor = stop
            del bank
    print(f"cache {name} current process wall time {time.monotonic() - t0:.1f}s", flush=True)


class TokenSplit:
    def __init__(self, root, name, split):
        folder = Path(root) / name
        self.path = folder / f"{split}.json"
        self.metadata = load_json(self.path)
        self.offsets = self.metadata["offsets"]
        if load_json(folder / f"{split}.state.json")["completed"] != len(self.metadata["ids"]):
            raise ValueError(f"token cache is incomplete: {folder}/{split}")
        self.tokens = np.load(folder / f"{split}.npy", mmap_mode="r")
        if self.tokens.shape != (self.offsets[-1], self.metadata["codebooks"]):
            raise ValueError(f"corrupt token cache shape: {folder}/{split}")

    def source(self):
        return {key: value for key, value in self.metadata.items()
                if key not in {"split", "offsets", "ids"}}
