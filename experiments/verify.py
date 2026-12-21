"""Recompute both dev metrics and paired intervals from the archived answers, without a GPU."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from nltk.translate.chrf_score import sentence_chrf
from sacrebleu.metrics import CHRF

HERE = Path(__file__).parent
ORIGINAL = Path("data/output/posttrain_ganstyle_sum.txt")
GUARDS = ("STA", "chrF1", "sim", "fl", "tiny")


def load_config():
    cfg = json.loads((HERE / "config.json").read_text())
    for path, digest in cfg["sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Digest mismatch: {path}")
    return cfg


def violations(row, base, policy):
    failed = [k for k in GUARDS if row[k] < base[k] - policy["max_drop"]]
    if row["low_sim"] > base["low_sim"] + policy["max_low_sim_rise"] + 1e-12:
        failed.append("low_sim")
    if row["empty"]:
        failed.append("empty")
    return failed


def select(cfg):
    with (HERE / "validation.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    metrics = {}
    for r in rows:
        if int(r["n"]) != 695 or r["name"] in metrics:
            raise ValueError("Invalid validation summary")
        row = {k: float(r[k]) for k in GUARDS}
        row.update(empty=int(r["empty"]), low_sim=int(r["low_sim_count"]) / int(r["n"]))
        metrics[r["name"]] = row
    valid = {
        name: r
        for name, r in metrics.items()
        if not violations(r, metrics["mix_s96"], cfg["selection"])
    }
    winner = max(valid, key=lambda key: valid[key]["STA"] * valid[key]["chrF1"])
    return winner, len(valid), len(rows)


def scores(texts, values, refs, counts):
    if len(texts) != len(refs) or not np.isfinite(values).all():
        raise ValueError("Incomplete scores")
    streams = [[r or None for r in col] for col in zip(*refs, strict=True)]
    metric = CHRF(beta=1, references=streams)
    # SacreBLEU 2.5.1 selects a reference per row before pooling n-gram counts.
    stats = np.asarray(metric._extract_corpus_statistics(texts, None))
    chrf = metric.corpus_score(texts, streams).score / 100
    np.testing.assert_allclose(
        metric._compute_score_from_stats(stats.sum(0)).score / 100, chrf
    )
    sta, sim, fl, tiny = values.T
    result = dict(
        STA=sta.mean(),
        chrF1=chrf,
        Q=sta.mean() * chrf,
        sim=sim.mean(),
        fl=fl.mean(),
        tiny=tiny.mean(),
        low_sim=np.mean(sim < 0.5),
        empty=sum(not s.strip() for s in texts),
    )
    # Preserve the 2022 NLTK call's concatenation of references for this column only.
    old = np.mean(
        [sentence_chrf(ref, text) for ref, text in zip(refs, texts, strict=True)]
    )
    result["legacy_product"] = result["STA"] * old
    draws = (
        counts
        @ sta
        / len(texts)
        * np.array(
            [metric._compute_score_from_stats(x).score / 100 for x in counts @ stats]
        )
    )
    return result, draws


def compare(cfg, path):
    with open("data/input/dev.tsv", newline="", encoding="utf-8") as f:
        refs = [
            [r[f"neutral_comment{i}"] for i in (1, 2, 3)]
            for r in csv.DictReader(f, delimiter="\t")
        ]
    original = ORIGINAL.read_text(encoding="utf-8").splitlines()
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    n = len(refs)
    if [int(r["id"]) for r in rows] != list(range(1, n + 1)):
        raise ValueError("Missing or reordered dev IDs")
    counts = (
        np.random.default_rng(cfg["seed"])
        .multinomial(n, np.full(n, 1 / n), size=cfg["selection"]["bootstrap_samples"])
        .astype(float)
    )
    results, draws = {}, {}
    for key in ("archive", "mix", "clean_copy"):
        texts = original if key == "archive" else [r[key + "_text"] for r in rows]
        values = np.array(
            [
                [float(r[key + "_" + m]) for m in ("STA", "sim", "fl", "tiny")]
                for r in rows
            ]
        )
        results[key], draws[key] = scores(texts, values, refs, counts)
        print(key, " ".join(f"{k}={v:.6f}" for k, v in results[key].items()))
    intervals = {}
    for key in ("archive", "mix"):
        diff = results["clean_copy"]["Q"] - results[key]["Q"]
        lo, hi = np.quantile(draws["clean_copy"] - draws[key], [0.025, 0.975])
        intervals[key] = (diff, lo, hi)
        print(
            f"clean_copy - {key}: delta Q {diff:+.6f}, paired 95% CI [{lo:+.6f}, {hi:+.6f}]"
        )
    failed = violations(results["clean_copy"], results["mix"], cfg["selection"])
    print(
        "dev violations",
        failed,
        "confirmed vs mix",
        not failed and intervals["mix"][1] > 0,
    )
    return results, intervals


if __name__ == "__main__":
    cfg = load_config()
    winner, n, total = select(cfg)
    print(f"Validation: {n} of {total} eligible, selected {winner}")
    if winner != "cleanCopy_s192__beam6rep2":
        raise ValueError("Validation selection does not match the saved dev run")
    compare(cfg, HERE / "dev.tsv")
