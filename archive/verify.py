"""Verify the six released checkpoints and check incremental CPU inference."""
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from waveform.inference import Layer, filterbank, forecast, restore
from autodl_fac.core import Predictor
from speechpred.train import load_model


class Incremental(Layer):
    """Cache delayed channels. A 27-hop warm start resets each utterance."""

    def forward(self, x):
        if not self.dt:
            return super().forward(x)
        f, t = self.df, self.dt
        a, b, c, d = self.norm(x).chunk(4, -1)
        if x.size(1) > 1:
            self.past = c[:, -t:].clone()
            delayed = F.pad(c[:, :-t], (0, 0, 0, 0, t, 0))
        else:
            delayed = self.past[:, :1]
            self.past = torch.cat([self.past[:, 1:], c], 1)
        v = torch.cat([F.pad(a[:, :, :-f], (0, 0, f, 0)),
                       F.pad(b[:, :, f:], (0, 0, 0, f)), delayed, d], -1)
        return x + self.proj(v) * self.gain


@torch.inference_mode()
def compare(ref, model, wave):
    target = forecast(ref, wave, 'cpu')
    outputs = []
    for i in range(len(target)):
        past = wave[i*200:i*200+16000][None]
        model.history = 27 if i == 0 else 6
        prediction = model(past[:, -200*model.history:])[:, -200:]
        outputs.append(filterbank(past, prediction).clamp(-1, 1))
    error = (torch.cat(outputs) - target).abs().max().item()
    if not error < 2e-5:
        raise ValueError(error)
    return len(outputs), error


def main():
    torch.set_num_threads(2)
    folder = Path(sys.argv[1])
    for line in Path('docs/SHA256SUMS').read_text().splitlines():
        digest, name = line.split()
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    for name in ('encodec', 'facodec'):
        load_model(folder / (name + '-lm.pt'), 'cpu')
    for name in ('token', 'emb', 'repair'):
        data = torch.load(folder / (name + '.pt'), map_location='cpu', weights_only=True)
        Predictor(name).load_state_dict(data['weights'])
        print(name, 'selected epoch', data['at'])
    ref = restore(folder / 'spectral.pt', 'cpu')
    model = restore(folder / 'spectral.pt', 'cpu')
    for layer in model.net:
        if isinstance(layer, Layer):
            layer.__class__ = Incremental
    print('All six checkpoints verified and loaded.')
    torch.manual_seed(611)
    print('Synthetic hops and max error', compare(ref, model, torch.randn(24000)*0.02))
    if '--dev' in sys.argv:
        from zipfile import ZipFile
        from speechpred.data import read_audio
        ids = json.loads(Path('waveform/panels.json').read_text())['dev']
        rows = json.loads(Path('data/manifests/wsjcam0.json').read_text())['records']
        valid = {r['id']: r['member'] for r in rows if r['split'] == 'valid'}
        with ZipFile('data/raw/final_proj_wsj0.zip') as z:
            results = [compare(ref, model, torch.from_numpy(read_audio(z, valid[i]))) for i in ids]
        print('Development utterances, hops, max error', len(results),
              sum(n for n, _ in results), max(e for _, e in results))


if __name__ == '__main__':
    main()
