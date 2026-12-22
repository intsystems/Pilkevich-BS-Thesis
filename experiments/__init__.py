"""Inputs shared by training, scoring and offline verification."""

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).parent
ORIGINAL = Path("data/output/posttrain_ganstyle_sum.txt")


def load_config():
    cfg = json.loads((HERE / "config.json").read_text())
    for path, digest in cfg["sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch: {path}")
    return cfg


def read_tsv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))
