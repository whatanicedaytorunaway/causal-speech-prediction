"""Forecast from an audio file containing only the observed prefix."""

from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from speechpred.codec import WEIGHTS, load_codec, weights_for
from speechpred.data import SAMPLE_RATE, resample, sha256, write_json
from speechpred.train import load_model


@torch.inference_mode()
def predict_file(source, checkpoint, output, forecast_frames, codec_device, model_device):
    observed, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    if not len(observed) or not np.isfinite(observed).all():
        raise ValueError("input audio is empty or non-finite")
    observed = resample(observed.mean(axis=1), sample_rate, SAMPLE_RATE)
    model, saved = load_model(checkpoint, model_device)
    name = saved["identity"]["codec"]
    if {file: sha256(WEIGHTS / file) for file in weights_for(name)} != saved["identity"]["weights_sha256"]:
        raise ValueError("checkpoint belongs to a different set of codec weights")
    codec = load_codec(name, codec_device)
    observed = observed[-codec.spec.sample_count(model.max_context):]
    scale = max(float(np.max(np.abs(observed))), 0.02)
    ids, timbre = codec.encode(observed[None] / scale, timbre=True)
    generated = model.generate(ids.to(model_device), forecast_frames).to(codec_device)
    wave = codec.decode(torch.cat((ids, generated), dim=1), timbre)[0]
    new = wave[codec.spec.sample_count(ids.shape[1]):] * scale
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sf.write(output, np.clip(new, -1, 1), SAMPLE_RATE, subtype="FLOAT")
    write_json(output.with_suffix(".json"), {
        "codec": name, "checkpoint_sha256": sha256(checkpoint),
        "frames_observed": ids.shape[1], "frames_predicted": forecast_frames,
        "samples_predicted": len(new), "sample_rate": SAMPLE_RATE,
    })
