"""Read training and validation records only when needed."""
import json
from functools import lru_cache
from pathlib import Path

ZIP = "data/raw/final_proj_wsj0.zip"


@lru_cache(maxsize=1)
def _records():
    return json.loads(Path("data/manifests/wsjcam0.json").read_text())["records"]


def training_records():
    return [r for r in _records() if r["split"] == "train"]


def panel(split):
    valid = {r["id"]: r for r in _records() if r["split"] == "valid" and r["samples"] >= 28800}
    ids = json.loads((Path(__file__).resolve().parents[1] / "panels.json").read_text())
    return [valid[k] for k in ids[split]]
