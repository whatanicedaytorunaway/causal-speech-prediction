import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from speechpred.codec import SPECS
from speechpred.data import resample, sha256, verify_archive
from speechpred.evaluate import aggregate_token_matches, infer_blocks, prefix_batch
from speechpred.model import CodecLM
from speechpred.train import windows


class RecordingCodec:
    spec = SPECS["facodec"]
    device = torch.device("cpu")

    def encode(self, audio, *, timbre=False):
        blocks = np.split(audio, audio.shape[-1] // self.spec.hop, axis=-1)
        ids = np.stack([np.rint(block.mean(axis=-1) * 300 + 400) for block in blocks], axis=-1)
        return torch.tensor(ids[:, :, None], dtype=torch.long), None

    def decode(self, ids, timbre):
        return ids[:, :, 0].repeat_interleave(self.spec.hop, dim=-1).numpy() / 1000


class PipelineTests(unittest.TestCase):
    def test_archive_checksum_matches_manifest(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "archive.zip"
            archive.write_bytes(b"audited version")
            manifest = {"archive_sha256": sha256(archive)}
            verify_archive(archive, manifest)
            archive.write_bytes(b"different data!")
            with self.assertRaisesRegex(ValueError, "archive checksum differs from the manifest"):
                verify_archive(archive, manifest)

    def test_resampling_preserves_batch(self):
        batch = np.stack([np.arange(1600, dtype=np.float32), np.zeros(1600, dtype=np.float32)])
        native = resample(batch, 16000, 24000)
        self.assertEqual(native.shape, (2, 2400))
        np.testing.assert_array_equal(native[1], 0)
        self.assertEqual(resample(native, 24000, 16000).shape, batch.shape)

    def test_windows_cover_adjacent_pairs_without_crossing_utterances(self):
        offsets = [0, 15, 20, 43]
        desired = {(c, c + 1) for left, right in zip(offsets, offsets[1:])
                   for c in range(left, right - 1)}
        for seed in (None, 13, 1443):
            rng = None if seed is None else np.random.default_rng(seed)
            segments = windows(offsets, 7, rng)
            actual = [(t, t + 1) for left, right in segments for t in range(left, right - 1)]
            self.assertCountEqual(actual, desired)
            self.assertLessEqual(max(right - left for left, right in segments), 8)

    def test_transformer_is_causal_and_generates_multiple_codebooks(self):
        torch.manual_seed(42)
        lm = CodecLM(3, 32, 16, 4, 2, 4, 0.0, 12, 8).eval()
        ids = torch.randint(0, 32, (1, 12, 3))
        changed = ids.clone()
        changed[:, -3:] = (changed[:, -3:] + 1) % 32
        torch.testing.assert_close(lm(ids)[:, :-3], lm(changed)[:, :-3])
        result = lm.generate(ids[:, :6], 8)
        self.assertEqual(result.shape, (1, 8, 3))
        self.assertTrue(((result >= 0) & (result < 32)).all())

    def test_rolling_predictions_never_observe_current_target(self):
        spec = SPECS["facodec"]
        wave = np.linspace(-0.8, 0.95, 16000 * 3, dtype=np.float32)
        altered = wave.copy()
        altered[16000:19200] = -0.42
        first = prefix_batch(wave, spec, [80], 80)
        changed = prefix_batch(altered, spec, [80], 80)
        np.testing.assert_array_equal(first, changed)
        codec = RecordingCodec()
        eval_args = (80, 16, 16, 3, ("repeat", "oracle"))
        reference, original = infer_blocks(codec, None, wave, *eval_args)
        _, other = infer_blocks(codec, None, altered, *eval_args)
        self.assertEqual(len(reference), 32000)
        np.testing.assert_array_equal(original["repeat"][:3200], other["repeat"][:3200])
        self.assertGreater(np.max(np.abs(original["oracle"][:3200] - other["oracle"][:3200])), 0.01)

    def test_token_matches_use_the_rolling_oracle_and_count_each_window(self):
        codec = RecordingCodec()
        wave = np.full(19200, 0.5, dtype=np.float32)
        diagnostic = {}
        _, prediction = infer_blocks(codec, None, wave, 80, 8, 16, 1,
                                     ("repeat", "oracle"), token_diagnostics=diagnostic)
        np.testing.assert_array_equal(prediction["repeat"], prediction["oracle"])
        report = aggregate_token_matches([{"token_agreement": diagnostic}])
        self.assertEqual(report["windows"], 2)
        self.assertEqual(report["match_fraction"]["repeat"], [[1.0]] * 8)


if __name__ == "__main__":
    unittest.main()
