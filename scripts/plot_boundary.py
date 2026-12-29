"""Plot matched test effects with correction on vs. off at fixed forecast IDs."""

import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("stoi", "pesq", "dnsmos")


def test_scores():
    scores = {"repair": {}, "aux_only": {}}
    with (ROOT / "evidence/paired_scores.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            if row["split"] != "test" or row["system"] not in scores:
                continue
            key = (row["speaker"], row["id"], row["frames"])
            group = scores[row["system"]]
            if key in group:
                raise ValueError(f"Duplicate test record for {key}")
            group[key] = np.array([float(row[m]) for m in METRICS])
    on, off = scores["repair"], scores["aux_only"]
    if on.keys() != off.keys() or len(on) != 651:
        raise ValueError("Expected 651 matched records")
    speaker = np.array([k[0] for k in on])
    return speaker, np.stack([on[k] - off[k] for k in on])


def main():
    speaker, differences = test_scores()
    names = np.unique(speaker)
    groups = (names[:, None] == speaker).astype(float)
    sizes = groups.sum(axis=1)
    changes = groups @ differences / sizes[:, None]
    rng = np.random.default_rng(1443)
    draws = rng.multinomial(len(names), np.ones(len(names)) / len(names), 4000)
    samples = (draws @ (groups @ differences)) / (draws @ sizes)[:, None]
    lower, upper = np.quantile(samples, [0.025, 0.975], axis=0)
    means = differences.mean(axis=0)
    with (ROOT / "evidence/contrasts.csv").open(newline="") as source:
        rows = {r["metric"]: r for r in csv.DictReader(source)
                if r["split"] == "test" and r["contrast"] == "repair minus aux_only"}
    archived = [[float(rows[m][k]) for m in METRICS] for k in ("delta", "low95", "high95")]
    np.testing.assert_allclose([means, lower, upper], archived, atol=1e-10)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.95), sharey=True)
    fig.subplots_adjust(left=.088, right=.973, bottom=.138, top=.74, wspace=.20)
    ink, muted, teal, orange = "#142e41", "#465d6e", "#037572", "#ba510c"
    fig.text(.023, .895, "Effect of boundary correction by speaker", size=17,
             color=ink, weight="bold")
    fig.text(.023, .819, "Correction on minus off   /   12.5 ms forecast   /   651 utterances",
             color=muted, size=11)
    fig.text(.975, .82, "Pooled estimate with 95% interval", ha="right",
             color=orange, weight="bold", size=10)
    y = np.arange(len(names))
    for i, (ax, title) in enumerate(zip(axes, ("STOI", "PESQ-WB", "DNSMOS OVR"))):
        ax.set_title(title, loc="left", fontsize=12, color=ink, weight="bold", pad=7)
        ax.set_yticks([*y, len(y)+.45], [*(f"S{j+1}" for j in y), "Pooled"])
        ax.set_ylim(len(y)+1.13, -.55)
        ax.axvline(0, color=muted, lw=1)
        ax.axhline(len(y)-.3, color="#b8c8d0", lw=.8)
        ax.hlines(y, 0, changes[:, i], lw=2, color="#8ccac5")
        ax.scatter(changes[:, i], y, color=teal, s=28, zorder=3)
        ax.errorbar(means[i], len(y)+.45,
                    xerr=[[means[i]-lower[i]], [upper[i]-means[i]]],
                    color=orange, fmt="D", ms=6, capsize=4, lw=2)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=muted, length=0, pad=6, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce5eb")
        ax.margins(x=.07)
    fig.savefig(ROOT / "docs/boundary.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
