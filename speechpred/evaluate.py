"""Strict waveform-prefix inference and aligned full-utterance evaluation."""

import concurrent.futures
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf
import torch

from speechpred.codec import FACODEC_NATIVE_ORACLE_HISTORY, WEIGHTS, load_codec, weights_for
from speechpred.data import SAMPLE_RATE, load_json, read_audio, sha256, take_subset, verify_archive, write_json
from speechpred.metrics import Metrics
from speechpred.train import load_model, peak_rss_mib, seed_everything

ROLLING_SYSTEMS = ("lm", "repeat", "oracle")
SYSTEMS = (*ROLLING_SYSTEMS, "full_oracle")
PRIMARY_METRICS = ("stoi", "pesq", "dnsmos")


def native_samples(frame, spec):
    """Map frame timestamps to the shared 16 kHz clock without accumulating rounding."""
    return spec.sample_count(frame)


def prefix_batch(wave, spec, frames, left, right=0):
    """Give the codec exactly the observed prefix, except for explicit oracle targets."""
    length = native_samples(left + right, spec)
    batch = np.zeros((len(frames), length), dtype=np.float32)
    for i, offset in enumerate(frames):
        boundary = native_samples(offset, spec)
        start = boundary - native_samples(left, spec)
        batch[i] = wave[start:start + length]
    return batch


def infer_blocks(codec, model, wave, context_frames, step_frames, warmup, batch_size,
                 systems=ROLLING_SYSTEMS, temperature=0.0, top_k=None,
                 token_diagnostics=None, native_oracle_encoder=None):
    spec = codec.spec
    if native_oracle_encoder is not None and step_frames != 1:
        raise ValueError("native oracle encoder requires a one-frame target")
    final = spec.frame_count(len(wave))
    # Round onto the block grid so compared signals always start and end together.
    starts = np.arange(context_frames, final - step_frames + 1, step_frames)
    if len(starts) == 0:
        raise ValueError("wave shorter than observed context and forecast")
    out = {system: [] for system in systems}
    matches = {}
    for left in range(0, len(starts), batch_size):
        offsets = starts[left:left + batch_size]
        observed = prefix_batch(wave, spec, offsets, context_frames)
        scaling = np.maximum(np.max(np.abs(observed), axis=1, keepdims=True), 0.02)
        known, side = codec.encode(observed / scaling, timbre=True)
        candidates = {}
        if "lm" in systems:
            candidates["lm"] = model.generate(
                known.to(next(model.parameters()).device), step_frames, temperature=temperature, top_k=top_k,
            ).to(codec.device)
        if "repeat" in systems:
            candidates["repeat"] = known[:, -1:].expand(-1, step_frames, -1)
        if "oracle" in systems:
            with_targets = prefix_batch(wave, spec, offsets, context_frames, step_frames)
            normalized = np.clip(with_targets / scaling, -1, 1)
            if native_oracle_encoder is None:
                oracle_ids, _ = codec.encode(normalized)
                candidates["oracle"] = oracle_ids[:, -step_frames:]
            else:
                candidates["oracle"] = native_oracle_encoder(normalized)
            if token_diagnostics is not None:
                for name in ("lm", "repeat"):
                    if name in candidates:
                        hits = (candidates[name] == candidates["oracle"]).sum(dim=0)
                        matches[name] = hits if name not in matches else matches[name] + hits
        # All systems receive the same observed warmup and past-only timbre.
        # Batch alternatives in a single decode call within each position group.
        prefixes = known[:, -warmup:]
        batch = torch.cat([torch.cat((prefixes, candidates[name]), dim=1)
                           for name in systems])
        conditioning = side.repeat(len(systems), 1) if side is not None else None
        decoded = codec.decode(batch, conditioning)
        segment = decoded[:, native_samples(warmup, spec):]
        for name, item in zip(systems, np.split(segment, len(systems), axis=0)):
            for offset, block, scale in zip(offsets, item, scaling[:, 0]):
                length = native_samples(offset + step_frames, spec) - native_samples(offset, spec)
                if len(block) < length:
                    block = np.pad(block, (0, length - len(block)), mode="edge")
                out[name].append(block[:length] * scale)
    reference = wave[native_samples(starts[0], spec):native_samples(starts[-1] + step_frames, spec)]
    if matches:
        token_diagnostics.update(windows=len(starts),
                                 matches={name: hits.tolist() for name, hits in matches.items()})
    return reference, {name: np.concatenate(blocks) for name, blocks in out.items()}


def full_oracle(codec, wave, start, n_samples):
    """Codec round-trip diagnostic with full true IDs and full-audio timbre."""
    scale = max(float(np.max(np.abs(wave))), 0.02)
    ids, side = codec.encode(wave[None] / scale, timbre=True)
    decoded = codec.decode(ids, side)[0] * scale
    stop = start + n_samples
    if len(decoded) < stop:
        raise ValueError(f"codec oracle is shorter than scoring interval: {len(decoded)} < {stop}")
    return decoded[start:stop]


def quantiles(frame_rows):
    report = {}
    for system in SYSTEMS:
        rows = [row["scores"][system] for row in frame_rows if system in row["scores"]]
        if not rows:
            continue
        report[system] = {}
        for metric in rows[0]:
            values = np.array([row[metric] for row in rows], dtype=float)
            report[system][metric] = {
                "n": len(values), "mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                "median": float(np.median(values)),
            }
    return report


def aggregate_token_matches(frame_rows):
    entries = [row["token_agreement"] for row in frame_rows if "token_agreement" in row]
    if not entries:
        return None
    windows = sum(entry["windows"] for entry in entries)
    matches = {name: np.sum([entry["matches"][name] for entry in entries], axis=0, dtype=np.int64)
               for name in entries[0]["matches"]}
    return {"reference": "rolling_oracle", "utterances": len(entries), "windows": windows,
            "match_fraction": {name: (hits / windows).tolist() for name, hits in matches.items()}}


def save_audio(directory, uid, reference, waves):
    target = directory / uid
    target.mkdir(parents=True, exist_ok=True)
    for name, wave in {"reference": reference, **waves}.items():
        path = target / f"{name}.wav"
        temp = path.with_suffix(".wav.tmp")
        sf.write(temp, wave, SAMPLE_RATE, format="WAV", subtype="FLOAT")
        temp.replace(path)


def audio_complete(directory, uid, systems, samples):
    for name in ("reference", *systems):
        try:
            info = sf.info(directory / uid / f"{name}.wav")
        except sf.SoundFileRuntimeError:
            return False
        if (info.samplerate, info.channels, info.frames) != (SAMPLE_RATE, 1, samples):
            return False
    return True


def read_rows(path, expected):
    rows = {}
    if path.exists():
        with path.open("rb+") as stream:
            while entry := stream.readline():
                if not entry.endswith(b"\n"):
                    stream.truncate(stream.tell() - len(entry))
                    break
                row = json.loads(entry)
                uid = row["id"]
                if uid not in expected or uid in rows:
                    raise ValueError(f"unexpected or duplicated scoring row: {uid}")
                rows[uid] = row
    return rows


def evaluate(codec_name, archive_file, manifest, config, checkpoint, result_dir, codec_device,
             model_device, protocol="block", limit=None, split="test", ids=None, *,
             facodec_native_reference=False):
    if facodec_native_reference and (codec_name != "facodec" or protocol != "native"):
        raise ValueError("reference execution is only used for native FACodec scoring")
    verify_archive(archive_file, manifest)
    result_dir = Path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    cfg = config["evaluation"]
    systems = SYSTEMS if cfg.get("full_oracle", False) else ROLLING_SYSTEMS
    model, metadata = load_model(checkpoint, model_device)
    identity = metadata["identity"]
    if identity["codec"] != codec_name or identity["archive_sha256"] != manifest["archive_sha256"]:
        raise ValueError("checkpoint codec or training archive does not match evaluation")
    weights = {file: sha256(WEIGHTS / file) for file in weights_for(codec_name)}
    if weights != identity["weights_sha256"]:
        raise ValueError("evaluation weights differ from training tokens")
    info_path = result_dir / "config.json"
    previous = load_json(info_path) if info_path.exists() else None
    # Resume native evaluations with the same decoder settings.
    fold_weights = (
        not facodec_native_reference
        and codec_name == "facodec" and protocol == "native" and codec_device.type == "mps"
        and (previous is None or previous.get("facodec_weight_norm_folded", False))
    )
    codec = load_codec(codec_name, codec_device, fold_weight_norm=fold_weights)
    oracle_history_key = "facodec_native_oracle_history_frames"
    use_tail_oracle = fold_weights and (
        previous is None or previous.get(oracle_history_key) == FACODEC_NATIVE_ORACLE_HISTORY
    )
    native_oracle_encoder = codec.encode_native_oracle if use_tail_oracle else None
    spec = codec.spec
    context_samples = cfg["context_ms"] * SAMPLE_RATE // 1000
    context = spec.frame_count(context_samples)
    if context > model.max_context or native_samples(context, spec) != context_samples:
        raise ValueError("evaluation context is not a complete native frame or exceeds model")
    block_samples = cfg["block_ms"] * SAMPLE_RATE // 1000
    step = 1 if protocol == "native" else spec.frame_count(block_samples)
    if protocol != "native" and native_samples(step, spec) != block_samples:
        raise ValueError("evaluation block size not expressible in native frames")
    warmup = min(context, spec.frame_count(cfg.get("decode_warmup_ms", 200) * SAMPLE_RATE // 1000))
    if warmup < 1 or step < 1:
        raise ValueError("invalid decode warmup or forecast length")
    rows = take_subset(manifest["records"], split, limit)
    if ids is not None:
        requested = set(ids)
        rows = [row for row in rows if row["id"] in requested]
        if {row["id"] for row in rows} != requested:
            raise ValueError("requested examples missing from the requested evaluation split")
    eligibility_samples = 13_000
    # Common eligibility for both codecs, including native protocol near minimum length.
    eligible = [row for row in rows if row["samples"] >= context_samples + eligibility_samples]
    run_info = {
        "codec": codec_name, "archive_sha256": manifest["archive_sha256"],
        "checkpoint_sha256": sha256(checkpoint), "best_epoch": metadata["epoch"],
        "split": split, "protocol": protocol, "context_frames": context, "forecast_frames": step,
        "forecast_ms": 1000 * step * spec.hop / spec.sample_rate, "context_ms": cfg["context_ms"],
        "decode_warmup_frames": warmup, "systems": list(systems), "limit": limit,
        "normalization": "current_prefix_peak_with_0.02_floor", "requested_ids": ids,
        "evaluation_config": cfg, "codec_device": str(codec_device), "model_device": str(model_device),
        "metrics_weights_sha256": {p: sha256(WEIGHTS / "DNSMOS" / p) for p in
                                   ["sig_bak_ovr.onnx", "model_v8.onnx"]},
        "eligible_count": len(eligible),
        "ineligible_ids": [row["id"] for row in rows if row["samples"] < context_samples + eligibility_samples],
    }
    if not eligible:
        raise ValueError("no eligible utterances")
    if fold_weights:
        run_info["facodec_weight_norm_folded"] = True
    if use_tail_oracle:
        run_info[oracle_history_key] = FACODEC_NATIVE_ORACLE_HISTORY
    if previous is not None and previous != run_info:
        raise ValueError("cannot resume a different evaluation in the same directory")
    write_json(info_path, run_info)

    detail = result_dir / "utterances.jsonl"
    expected = {row["id"] for row in eligible}
    existing = read_rows(detail, expected)
    measure = Metrics(WEIGHTS, threads=1)
    keep_audio = set(sorted(expected)[:3]) | (set(ids) if ids is not None else set())
    audio_dir = result_dir / "audio"
    initial = time.monotonic()

    def score(reference, waves):
        return {system: measure(reference, wave) for system, wave in waves.items()}

    # One CPU scoring worker overlaps PESQ and DNSMOS with the next codec inference.
    with ZipFile(archive_file) as archive, detail.open("a", encoding="utf-8") as output, \
            concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pending = None

        def write_scored_utterance(pending_result):
            record, future, started = pending_result
            record["scores"] = future.result()
            record["metric_elapsed_with_overlap"] = time.monotonic() - started
            output.write(json.dumps(record, allow_nan=False) + "\n")
            output.flush()
            existing[record["id"]] = record
            n = len(existing)
            if n % 20 == 0 or n == len(eligible) or n == 1:
                print(f"{codec_name}/{protocol} {n}/{len(eligible)} {time.monotonic() - initial:.1f}s", flush=True)

        for row in eligible:
            uid = row["id"]
            retained = existing.get(uid)
            if retained is not None and (
                uid not in keep_audio or audio_complete(audio_dir, uid, systems, retained["samples_scored"])
            ):
                continue
            wave = read_audio(archive, row["member"])
            if cfg.get("temperature", 0.0) > 0:
                seed = int.from_bytes(hashlib.sha256(row["id"].encode()).digest()[:4], "big")
                seed_everything(seed)
            start = time.monotonic()
            token_diagnostics = {}
            reference, predictions = infer_blocks(
                codec, model, wave, context, step, warmup, cfg["batch_size"],
                temperature=cfg.get("temperature", 0.0), top_k=cfg.get("top_k"),
                token_diagnostics=token_diagnostics,
                native_oracle_encoder=native_oracle_encoder,
            )
            if "full_oracle" in systems:
                predictions["full_oracle"] = full_oracle(codec, wave, context_samples, len(reference))
            predictions = {name: np.clip(prediction, -1, 1) for name, prediction in predictions.items()}
            inference_seconds = time.monotonic() - start
            if pending is not None:
                write_scored_utterance(pending)
                pending = None
            if retained is not None:
                recovered_scores = score(reference, predictions)
                if len(reference) != retained["samples_scored"] or any(
                    not np.isclose(value, retained["scores"][system][metric], atol=2e-5, rtol=1e-5)
                    for system, values in recovered_scores.items() for metric, value in values.items()
                ):
                    raise ValueError(f"reconstructed WAV scores differ from the saved scores: {uid}")
                save_audio(audio_dir, uid, reference, predictions)
                print(f"restored audio for {codec_name}/{protocol} {uid}", flush=True)
                continue
            if uid in keep_audio:
                save_audio(audio_dir, uid, reference, predictions)
            record = {"id": uid, "speaker": row["speaker"], "samples_scored": len(reference),
                      "codec_inference_seconds": inference_seconds, "rss_mib": peak_rss_mib()}
            if token_diagnostics:
                record["token_agreement"] = token_diagnostics
            pending = (record, pool.submit(score, reference, predictions), time.monotonic())
        if pending is not None:
            write_scored_utterance(pending)

    statistics = quantiles(existing.values())
    write_json(result_dir / "summary.json", {**run_info, "statistics": statistics,
               "token_agreement": aggregate_token_matches(existing.values()),
               "aggregate_inference_seconds": sum(row["codec_inference_seconds"] for row in existing.values()),
               "utterances_scored": len(existing)})
    print(json.dumps(statistics, indent=2), flush=True)
