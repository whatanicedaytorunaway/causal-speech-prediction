"""Score one fixed waveform forecaster from a training recipe or saved weights."""

from inference import restore, forecast, next_hop
from speechpred.metrics import Metrics
from speechpred.data import read_audio
from zipfile import ZipFile
from pathlib import Path
import argparse, json, torch, numpy as np


import hashlib


def peak(w, y):
    b = w.unfold(0, 16200, 200)[:, 14800:]
    t = b[:, 1200:].contiguous()
    dots = torch.fft.irfft(
        torch.fft.rfft(b, 2048) * torch.fft.rfft(y, 2048).conj(), 2048
    )[:, :1201].sum(0)
    c = dots.flip(0) / (t.norm() * y.norm() + 1e-12)
    return [c[0].item(), c[200].item(), int(c.abs().argmax()), c.abs().max().item()]


def verify(path, digest, device):
    records = list(map(json.loads, path.open()))
    assert [r["id"] for r in records] == json.load(open("waveform/panels.json"))[
        "reserve"
    ]
    assert len(records) == 200
    for r in records:
        assert r["weights"] == digest and r["device"] == device and r["error"] < 2e-5
        assert len(r["metrics"]) == 6 and np.isfinite(list(r["metrics"].values())).all()
    lag = np.asarray([r["lag"] for r in records])
    assert np.isfinite(lag).all()
    assert (lag[:, 2] <= 2).sum() >= 190 and lag[:, 0].mean() > lag[:, 1].mean()
    print("Confirmation passed", int((lag[:, 2] <= 2).sum()), "aligned")


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--weights", default=list(json.load(open("waveform/recipe.json")))[-1]
    )
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument(
        "--split", choices=["dev", "select", "reserve", "test"], default="dev"
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, help="development smoke check only")
    p.add_argument("--confirmation", type=Path, default=Path("confirmation.jsonl"))
    a = p.parse_args()
    digest = hashlib.sha256(Path(a.weights).read_bytes()).hexdigest()
    if a.split == "test":
        verify(a.confirmation, digest, a.device)
    if a.limit is not None and (a.split != "dev" or a.limit < 1):
        p.error("Only development permits a positive limit")
    torch.set_num_threads(2)
    data = json.load(open("data/manifests/wsjcam0.json"))["records"]
    if a.split == "test":
        rows = [r for r in data if r["split"] == "test"]
    else:
        ids = json.load(open("waveform/panels.json"))[a.split]
        valid = {r["id"]: r for r in data if r["split"] == "valid"}
        rows = [valid[i] for i in ids]
    assert len(rows) == dict(dev=40, select=60, reserve=200, test=651)[a.split]
    net = restore(a.weights, a.device)
    metric = Metrics("artifacts/weights")
    values = []
    with ZipFile("data/raw/final_proj_wsj0.zip") as z, a.output.open("x") as out:
        for r in rows[: a.limit]:
            x = torch.from_numpy(read_audio(z, r["member"]))
            y = forecast(net, x, a.device)
            i = len(y) // 2
            assert len(y) == (r["samples"] - 16000) // 200
            err = (
                (y[i] - next_hop(net, x[: 16000 + 200 * i], a.device))
                .abs()
                .max()
                .item()
            )
            assert err < 2e-5
            v = metric(x[16000 : 16000 + y.numel()].numpy(), y.flatten().numpy())
            print(
                json.dumps(
                    dict(
                        id=r["id"],
                        speaker=r["speaker"],
                        frames=len(y),
                        metrics=v,
                        error=err,
                        lag=peak(x, y),
                        weights=digest,
                        device=a.device,
                    ),
                    allow_nan=False,
                ),
                file=out,
                flush=True,
            )
            values.append(list(v.values()))
    print(dict(zip(v, np.mean(values, 0))))
    if a.split == "reserve":
        verify(a.output, digest, a.device)


if __name__ == "__main__":
    main()
