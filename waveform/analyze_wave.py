"""Recompute screening, confirmation, and paired speaker intervals from CSVs."""

import csv, json, numpy as np
from pathlib import Path

D = Path(__file__).parent / "evidence"
system = json.loads((D / "system.json").read_text())["model"]


def rows(split):
    with (D / (split + ".csv")).open() as f:
        return list(csv.DictReader(f))


def matrix(a, keys):
    x = np.asarray([[float(r[k]) for k in keys.split()] for r in a])
    assert np.isfinite(x).all()
    return x


def describe(a, n):
    assert len(a) == len({r["id"] for r in a}) == n
    assert max(float(r["prefix_error"]) for r in a) < 2e-5
    x = matrix(a, "stoi pesq dnsmos dnsmos_sig dnsmos_bak dnsmos_p808")
    lag = matrix(a, "lag0 lag200 peak_lag")
    aligned = sum(lag[:, 2] <= 2)
    print(a[0]["model"], n, "aligned", aligned, "mean", x.mean(0), "sd", x.std(0))
    if n == 60:
        gap = 1 - x.mean(0)[:3] / [0.849, 3.221, 3.558]
        return (gap.max(), gap.mean()) if aligned >= 57 else None
    assert aligned >= 0.95 * n and lag[:, 0].mean() > lag[:, 1].mean()
    s = np.array([r["speaker"] for r in a])
    g = np.unique(s)
    assert len(g) == (10 if n == 200 else 8)
    m = g[:, None] == s
    c = np.random.default_rng(611).multinomial(len(g), np.ones(len(g)) / len(g), 20000)

    def interval(v):
        return np.quantile(
            (c @ (m @ v)) / (c @ m.sum(1))[:, None], [0.025, 0.975], axis=0
        )

    print("frames", sum(int(r["frames"]) for r in a), "CI", interval(x))
    if n == 651:
        delta = x[:, :3] - matrix(a, "prior_stoi prior_pesq prior_dnsmos")
        print("paired changes", delta.mean(0), "CI", interval(delta))
        for name in g:
            print(name, (s == name).sum(), delta[s == name].mean(0))


a = rows("control")
assert len(a) == 40
print(
    "development, raw then filtered",
    matrix(a, "raw_stoi raw_pesq raw_dnsmos stoi pesq dnsmos").mean(0),
)
a = rows("select")
scores = {}
for name in dict.fromkeys(r["model"] for r in a):
    score = describe([r for r in a if r["model"] == name], 60)
    if score is not None:
        scores[name] = score
assert min(scores, key=scores.get) == system
for split, n in [("reserve", 200), ("test", 651)]:
    a = rows(split)
    assert all(r["model"] == system for r in a)
    describe(a, n)

for epoch in range(4, 21, 4):
    items = [r for r in rows("attention") if int(r["pass"]) == epoch]
    assert len(items) == 40 and {r["id"] for r in items} == {
        r["id"] for r in rows("control")
    }
    print("attention", epoch, matrix(items, "stoi pesq dnsmos").mean(0))
