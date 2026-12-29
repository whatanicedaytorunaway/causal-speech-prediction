"""Frozen codec adapters. Arrays use [batch, frame, codebook] throughout."""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from speechpred.data import SAMPLE_RATE, resample

WEIGHTS = Path("artifacts/weights")
AMPHION = Path("artifacts/sources/amphion")
VOCAB_SIZE = 1024
FACODEC_NATIVE_ORACLE_HISTORY = 32


@dataclass(frozen=True)
class CodecSpec:
    sample_rate: int
    hop: int
    codebooks: int

    def frame_count(self, samples):
        return samples * self.sample_rate // (SAMPLE_RATE * self.hop)

    def sample_count(self, frames):
        return (frames * self.hop * SAMPLE_RATE + self.sample_rate // 2) // self.sample_rate


SPECS = {"encodec": CodecSpec(24_000, 320, 8), "facodec": CodecSpec(16_000, 200, 6)}


class Codec:
    def __init__(self, name, device):
        self.spec = SPECS[name]
        self.name = name
        self.device = device

    @torch.inference_mode()
    def encode(self, waves, *, timbre=False):
        """Encode a uniform batch of mono 16 kHz waveforms without future padding."""
        if waves.ndim != 2:
            raise ValueError("expected [batch, samples]")
        native = resample(waves, SAMPLE_RATE, self.spec.sample_rate)
        # Trim to complete analysis frames. Exact-frame evaluation boundaries are
        # chosen on a common grid, so this does not truncate evaluation context.
        full = (native.shape[-1] // self.spec.hop) * self.spec.hop
        if full < self.spec.hop * 2:
            raise ValueError("codec input must contain at least two frames")
        x = torch.from_numpy(np.ascontiguousarray(native[:, :full])).to(self.device)[:, None]
        ids, side = self._encode(x, timbre)
        expected = (len(waves), full // self.spec.hop, self.spec.codebooks)
        if ids.shape != expected:
            raise ValueError(f"expected token shape {expected}, got {ids.shape}")
        return ids, side

    @torch.inference_mode()
    def decode(self, ids, side):
        native = self._decode(ids.to(self.device, dtype=torch.long), side)
        expected = ids.shape[1] * self.spec.hop
        if native.shape != (len(ids), 1, expected):
            raise ValueError(f"expected {expected} decoded samples, got {native.shape}")
        wave = resample(native[:, 0].float().cpu().numpy(), self.spec.sample_rate, SAMPLE_RATE)
        return wave[:, :self.spec.sample_count(ids.shape[1])]


class EnCodec(Codec):
    def __init__(self, device, weights):
        from encodec import EncodecModel

        super().__init__("encodec", device)
        self.model = EncodecModel.encodec_model_24khz(repository=weights)
        self.model.set_target_bandwidth(6.0)
        self.model.to(device).eval().requires_grad_(False)

    def _encode(self, x, timbre):
        (codes, scale), = self.model.encode(x)
        if scale is not None:
            raise ValueError("unexpected adaptive amplitude scale in the causal 24 kHz checkpoint")
        return codes.transpose(1, 2), None

    def _decode(self, ids, side):
        return self.model.decode([(ids.transpose(1, 2), None)])


class FACodec(Codec):
    def __init__(self, device, weights, amphion, *, fold_weight_norm=False):
        super().__init__("facodec", device)
        if not amphion.is_dir():
            raise FileNotFoundError(f"Amphion source not installed: {amphion}")
        sys.path.insert(0, str(amphion.resolve()))
        from models.codec.ns3_codec import FACodecDecoder, FACodecEncoder

        self.encoder = FACodecEncoder(ngf=32, up_ratios=[2, 4, 5, 5], out_channels=256)
        self.decoder = FACodecDecoder(
            in_channels=256, upsample_initial_channel=1024, ngf=32,
            up_ratios=[5, 5, 4, 2], vq_num_q_c=2, vq_num_q_p=1, vq_num_q_r=3,
            vq_dim=256, codebook_dim=8, codebook_size_prosody=10,
            codebook_size_content=10, codebook_size_residual=10,
            use_gr_x_timbre=True, use_gr_residual_f0=True, use_gr_residual_phone=True,
        )
        for component, part in [(self.encoder, "encoder"), (self.decoder, "decoder")]:
            checkpoint = weights / f"ns3_facodec_{part}.bin"
            component.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            component.to(device).eval()
            if fold_weight_norm:
                component.remove_weight_norm()
            component.requires_grad_(False)

    def _encode(self, x, timbre):
        features = self.encoder(x)
        if timbre:
            _, ids, _, _, side = self.decoder(features, eval_vq=False, vq=True)
        else:
            _, ids, _, _ = self.decoder.quantize(features)
            side = None
        return ids.permute(1, 2, 0), side

    def _decode(self, ids, side):
        if side is None:
            raise ValueError("FACodec reconstruction needs a past-only timbre embedding")
        embeddings = self.decoder.vq2emb(ids.permute(2, 0, 1))
        return self.decoder.inference(embeddings, side.to(self.device))

    @torch.inference_mode()
    def encode_native_oracle(self, normalized_windows):
        """Get the last target ID frame with its full encoder receptive field."""
        # This frozen Amphion encoder uses at most 5126 input samples to the
        # left of a frame timestamp. Start the retained tail on the hop grid.
        retained = (FACODEC_NATIVE_ORACLE_HISTORY + 1) * self.spec.hop
        tail = np.ascontiguousarray(normalized_windows[:, -retained:])
        features = self.encoder(torch.from_numpy(tail).to(self.device)[:, None])
        # Frozen residual vector quantization is independent across time.
        _, ids, _, _ = self.decoder.quantize(features[:, :, -1:])
        return ids.permute(1, 2, 0)


def device_for(choice):
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(choice)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    return device


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_codec(name, device, weights=WEIGHTS, amphion=AMPHION, *, fold_weight_norm=False):
    weights = Path(weights)
    if name == "encodec":
        return EnCodec(device, weights)
    if name == "facodec":
        return FACodec(device, weights, Path(amphion), fold_weight_norm=fold_weight_norm)
    raise ValueError(f"unknown codec: {name}")


def weights_for(name):
    if name == "encodec":
        return ["encodec_24khz-d7cc33bc.th"]
    return ["ns3_facodec_encoder.bin", "ns3_facodec_decoder.bin"]
