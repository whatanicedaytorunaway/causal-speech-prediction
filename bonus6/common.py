import sys, json, hashlib, os
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import torch
import torch.nn.functional as F

from speechpred.data import read_audio

D = Path("bonus6")
ZIP = "data/raw/final_proj_wsj0.zip"
rows = json.load(open("data/manifests/wsjcam0.json"))["records"]
valid = {r["id"]: r for r in rows if r["split"] == "valid" and r["samples"] >= 28800}
train = [r for r in rows if r["split"] == "train"]


def panel(split):
    return [valid[k] for k in json.load(open(D / "panels.json"))[split]]
