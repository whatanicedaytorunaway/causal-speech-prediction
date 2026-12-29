"""Summarize the original CPU timing trace, excluding each first hop."""
import json
from pathlib import Path

import numpy as np

with Path(__file__).with_name("timing.jsonl").open() as source:
    records = [json.loads(line) for line in source]
steady = np.concatenate([row["ms"][1:] for row in records])
print("Utterances", len(records), "steady-state steps", steady.size)
print("Maximum waveform difference", max(row["error"] for row in records))
print("Initialization median (ms)", np.median([r["ms"][0] for r in records]))
print("Steady-state median, p95, p99 (ms)", np.percentile(steady, [50, 95, 99]))
print("Steps above 12.5 ms", np.count_nonzero(steady > 12.5))
