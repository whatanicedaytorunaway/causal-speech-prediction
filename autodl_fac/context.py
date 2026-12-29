"""Measure last-frame code stability on one fixed origin per validation utterance."""
import csv
from zipfile import ZipFile
import torch
from speechpred.codec import load_codec
from speechpred.data import load_json, read_audio
from .check import ARCHIVE, MANIFEST
from .pipeline import panel
from .core import PAST, HOP, history, labels, quant


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    codec = load_codec("facodec", torch.device("cpu"))
    rows = panel(load_json(MANIFEST)["records"], {"valid_per_speaker": 20})
    with ZipFile(ARCHIVE) as z, open("context.csv", "x", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "speaker", "origin_samples", *[f"same_{i}" for i in range(6)]])
        for i in range(0, len(rows), 8):
            group = rows[i:i+8]
            windows = [torch.from_numpy(read_audio(z, r["member"])).unfold(0, PAST+HOP, HOP)
                       for r in group]
            x = torch.stack([w[len(w)//2] for w in windows])
            past = x[:, :PAST]
            ids, _, s, _ = history(codec, past, True)
            extended, _ = quant(codec, labels(codec, past, x[:, PAST:], s))
            same = (ids[:, -1] == extended[:, 0]).int().tolist()
            for r, w, flags in zip(group, windows, same):
                writer.writerow([r["id"], r["speaker"], PAST+HOP*(len(w)//2), *flags])


if __name__ == "__main__":
    main()
