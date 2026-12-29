"""Read the course archive without duplicating its audio on disk."""

import hashlib
import io
import json
import re
from collections import Counter, defaultdict
from math import gcd
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SAMPLE_RATE = 16_000
SPLITS = {"si_tr_s": "train", "si_dt_05": "valid", "si_et_05": "test"}


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temp.replace(path)


def sha256(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_archive(path, manifest):
    actual = sha256(path)
    expected = manifest["archive_sha256"]
    if actual != expected:
        raise ValueError(f"archive checksum differs from the manifest: {path} ({actual} != {expected})")


def load_json(path):
    with open(path, encoding="utf-8") as stream:
        return json.load(stream)


def read_audio(archive, member):
    with archive.open(member) as file:
        samples, rate = sf.read(io.BytesIO(file.read()), dtype="float32", always_2d=True)
    if rate != SAMPLE_RATE or samples.shape[1] != 1 or not np.isfinite(samples).all():
        raise ValueError(f"expected finite mono 16 kHz speech: {member}, {rate}, {samples.shape}")
    return samples[:, 0]


def resample(samples, source_rate, output_rate):
    if source_rate == output_rate:
        return samples
    divisor = gcd(source_rate, output_rate)
    return resample_poly(samples, output_rate // divisor, source_rate // divisor, axis=-1).astype(
        np.float32, copy=False
    )


def preprocess(archive_path, output_path):
    """Build a split manifest and check for overlapping speakers, IDs, or audio."""
    records = []
    speakers = defaultdict(set)
    stems = defaultdict(set)
    audio_hashes = defaultdict(set)
    excluded = Counter()
    with ZipFile(archive_path) as archive:
        members = [item for item in archive.infolist() if not item.is_dir()]
        if len(set(item.filename for item in members)) != len(members):
            raise ValueError("duplicate ZIP member names")
        for item in sorted(members, key=lambda item: item.filename):
            path = PurePosixPath(item.filename)
            if path.suffix.lower() != ".wav" or "__MACOSX" in path.parts or path.name.startswith("."):
                continue
            splits = [SPLITS[part.lower()] for part in path.parts[:-2] if part.lower() in SPLITS]
            if not splits:
                excluded[path.parts[-3] if len(path.parts) >= 3 else "unknown"] += 1
                continue
            if len(splits) != 1 or not re.fullmatch(r"[a-zA-Z0-9]{3}", path.parent.name):
                raise ValueError(f"ambiguous split or speaker: {path}")
            split, speaker, stem = splits[0], path.parent.name.lower(), path.stem.lower()
            if not stem.startswith(speaker):
                raise ValueError(f"speaker path and utterance ID disagree: {path}")
            wave = read_audio(archive, item)
            peak = float(np.max(np.abs(wave), initial=0))
            if not peak:
                raise ValueError(f"empty or silent file: {path}")
            pcm_hash = hashlib.sha256(wave.astype("<f4", copy=False).tobytes()).hexdigest()
            speakers[speaker].add(split)
            stems[stem].add(split)
            audio_hashes[pcm_hash].add(split)
            records.append({
                "id": stem, "member": item.filename, "split": split,
                "speaker": speaker, "samples": len(wave), "peak": peak,
                "pcm_sha256": pcm_hash, "zip_crc32": f"{item.CRC:08x}",
            })

    for label, groups in [("speaker", speakers), ("utterance", stems), ("audio hash", audio_hashes)]:
        overlaps = {key: sorted(value) for key, value in groups.items() if len(value) > 1}
        if overlaps:
            raise ValueError(f"{label} leakage across splits: {overlaps}")
    if len(stems) != len(records):
        raise ValueError("ambiguous repeated utterance IDs")
    stats = {}
    for split in SPLITS.values():
        subset = [row for row in records if row["split"] == split]
        if not subset:
            raise ValueError(f"missing required {split} split")
        stats[split] = {
            "utterances": len(subset),
            "speakers": len({row["speaker"] for row in subset}),
            "hours": sum(row["samples"] for row in subset) / (3600 * SAMPLE_RATE),
            "duplicate_pcm_within_split": len(subset) - len({row["pcm_sha256"] for row in subset}),
        }
    manifest = {"archive_sha256": sha256(archive_path), "sample_rate": SAMPLE_RATE,
                "stats": stats, "excluded_wav": dict(excluded), "records": records}
    write_json(output_path, manifest)
    print(json.dumps({k: v for k, v in manifest.items() if k != "records"}, indent=2))
    return manifest


def normalized(archive, row):
    return read_audio(archive, row["member"]) / row["peak"]


def take_subset(rows, split, limit=None):
    subset = [row for row in rows if row["split"] == split]
    if limit is None:
        return subset
    # A fixed hash avoids spending the entire smoke test on the first speaker.
    return sorted(subset, key=lambda row: hashlib.sha256(row["id"].encode()).digest())[:limit]
