"""Recompute all four neural scores on CPU from public checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from experiments.verify import ORIGINAL, HERE, compare, load_config
from nlp_adapter.evaluation import metrics


@torch.inference_mode()
def rescore(cfg, run, output):
    with open("data/input/dev.tsv", encoding="utf-8", newline="") as f:
        source = [r["toxic_comment"] for r in csv.DictReader(f, delimiter="\t")]
    texts = {"archive": ORIGINAL.read_text(encoding="utf-8").splitlines()}
    if run is None:
        with (HERE / "dev.tsv").open(encoding="utf-8", newline="") as f:
            saved = list(csv.DictReader(f, delimiter="\t"))
        for key in ("mix", "clean_copy"):
            texts[key] = [r[key + "_text"] for r in saved]
    else:
        for key, folder in (("mix", "mix_s96"), ("clean_copy", "cleanCopy_s192")):
            texts[key] = json.loads(
                (run / folder / "dev.json").read_text(encoding="utf-8")
            )
    rows = [dict(id=i + 1) for i in range(len(source))]
    for key, answers in texts.items():
        if len(answers) != len(source) or not all(isinstance(s, str) for s in answers):
            raise ValueError(f"{key}: expected one string per dev source")
        if key != "archive":
            for row, answer in zip(rows, answers, strict=True):
                row[key + "_text"] = answer

    for metric in ("sta", "sim", "fl", "tiny"):
        name, revision = cfg["models"][metric]
        tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        cls = AutoModel if metric == "sim" else AutoModelForSequenceClassification
        model = cls.from_pretrained(name, revision=revision).eval()
        for key, answers in texts.items():
            if metric == "sta":
                if model.config.id2label[1] != "toxic":
                    raise ValueError("Unexpected toxicity labels")
                values = metrics.evaluate_style(
                    model, tokenizer, answers, target_label=0
                )
            elif metric == "sim":
                values = metrics.evaluate_cosine_similarity(
                    model, tokenizer, source, answers
                )
            elif metric == "fl":
                values = metrics.evaluate_cola_relative(
                    model, tokenizer, source, answers
                )
            else:
                parts = []
                for i in range(0, len(answers), 32):
                    data = tokenizer(
                        answers[i : i + 32],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=512,
                    )
                    parts.append(model(**data).logits.sigmoid()[:, 0].numpy())
                values = np.concatenate(parts)
            column = "STA" if metric == "sta" else metric
            for row, value in zip(rows, values, strict=True):
                row[f"{key}_{column}"] = float(value)
        del model
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=rows[0], delimiter="\t", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run",
        type=Path,
        help="Use this training directory instead of the archived answers",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config()
    rescore(cfg, args.run, args.output)
    compare(cfg, args.output)
