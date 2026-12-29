"""Utterance-level reference-based and non-intrusive 16 kHz metrics."""

import importlib
from pathlib import Path

import numpy as np
import torch
from pesq import pesq
from pystoi import stoi

from speechpred.data import SAMPLE_RATE


def check_dnsmos_assets(weights):
    weights = Path(weights).resolve()
    for name in ("sig_bak_ovr.onnx", "model_v8.onnx"):
        path = weights / "DNSMOS" / name
        if not path.is_file():
            raise FileNotFoundError(f"missing local DNSMOS model: {path}")
    return weights


class Metrics:
    def __init__(self, weights, threads=1):
        self.weights = check_dnsmos_assets(weights)
        self.threads = threads
        self.dnsmos = importlib.import_module("torchmetrics.functional.audio.dnsmos")

    def __call__(self, reference, prediction):
        if reference.shape != prediction.shape or reference.ndim != 1:
            raise ValueError("metrics require aligned mono input arrays")
        if len(prediction) < int(0.8 * SAMPLE_RATE):
            raise ValueError("insufficient speech duration for utterance-level scores")
        if not np.isfinite(prediction).all():
            raise FloatingPointError("non-finite reconstructed waveform")
        self.dnsmos.DNSMOS_DIR = str(self.weights)
        dns = self.dnsmos.deep_noise_suppression_mean_opinion_score(
            torch.as_tensor(prediction, dtype=torch.float32), SAMPLE_RATE, False,
            device="cpu", num_threads=self.threads,
        ).numpy()
        return {
            "stoi": float(stoi(reference, prediction, SAMPLE_RATE, extended=False)),
            "pesq": float(pesq(SAMPLE_RATE, reference, prediction, "wb")),
            "dnsmos": float(dns[3]), "dnsmos_sig": float(dns[1]),
            "dnsmos_bak": float(dns[2]), "dnsmos_p808": float(dns[0]),
        }
