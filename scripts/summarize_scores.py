"""Summarize the 200 ms test from per-utterance scores."""
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from speechpred.report import cluster_interval

METRICS = ("stoi", "pesq", "dnsmos")
CODECS = ("encodec", "facodec")
SYSTEMS = ("lm", "repeat", "oracle", "full_oracle")
SCORES = Path(__file__).resolve().parents[1] / "evidence" / "block_scores.csv"


def load_scores(path):
    groups = defaultdict(dict)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["id"], row["speaker"], int(row["samples_scored"]))
            group = groups[row["codec"], row["system"]]
            if key in group:
                raise ValueError(f"Duplicate score for {key[0]}")
            group[key] = [float(row[metric]) for metric in METRICS]
    if set(groups) != {(codec, system) for codec in CODECS for system in SYSTEMS}:
        raise ValueError("The score file must contain both codecs and all four systems")
    keys = sorted(groups["encodec", "lm"])
    if not keys or any(set(rows) != set(keys) for rows in groups.values()):
        raise ValueError("All systems must share the same utterances and durations")
    speakers = np.array([speaker for _, speaker, _ in keys])
    scores = {group: np.array([rows[key] for key in keys]) for group, rows in groups.items()}
    return speakers, scores


def main():
    speakers, scores = load_scores(SCORES)
    print(f"{len(speakers)} paired utterances, {len(set(speakers))} speakers\n")
    print("Means and sample standard deviations")
    for codec in CODECS:
        for system in SYSTEMS:
            rows = scores[codec, system]
            values = zip(rows.mean(axis=0), rows.std(axis=0, ddof=1), strict=True)
            detail = "  ".join(
                f"{label} {mu:.4f} ± {sd:.4f}" for label, (mu, sd) in zip(METRICS, values, strict=True)
            )
            print(f"{codec} {system:<11} {detail}")

    print("\nPaired mean differences and 95% speaker-bootstrap intervals")
    pairs = [(("facodec", "lm"), ("encodec", "lm"))]
    pairs.extend(((codec, "lm"), (codec, "repeat")) for codec in CODECS)
    pairs.extend(((codec, "oracle"), (codec, "lm")) for codec in CODECS)
    for a, b in pairs:
        print(f"{' '.join(a)} minus {' '.join(b)}")
        for metric, values in zip(METRICS, (scores[a] - scores[b]).T, strict=True):
            low, high = cluster_interval(values, speakers)
            print(f"  {metric:<6} {values.mean():+.4f} [{low:+.4f}, {high:+.4f}]")


if __name__ == "__main__":
    main()
