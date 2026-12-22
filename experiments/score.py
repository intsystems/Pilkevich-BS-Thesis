"""Recompute all four neural scores on CPU from public checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoModel, AutoModelForSequenceClassification

from experiments import HERE, ORIGINAL, load_config, read_tsv
from experiments.verify import compare
from nlp_adapter.evaluation import metrics
from nlp_adapter.utils import load_model


@torch.inference_mode()
def rescore(cfg, run, output):
    source = [r["toxic_comment"] for r in read_tsv("data/input/dev.tsv")]
    texts = {"archive": ORIGINAL.read_text(encoding="utf-8").splitlines()}
    if run is None:
        saved = read_tsv(HERE / "dev.tsv")
        for key in ("mix", "clean_copy"):
            texts[key] = [r[key + "_text"] for r in saved]
    else:
        for key, folder in (("mix", "mix_s96"), ("clean_copy", "cleanCopy_s192")):
            texts[key] = json.loads(
                (run / folder / "dev.json").read_text(encoding="utf-8")
            )
    columns = {"id": range(1, len(source) + 1)}
    for key, answers in texts.items():
        if (
            not isinstance(answers, list)
            or len(answers) != len(source)
            or not all(isinstance(s, str) for s in answers)
        ):
            raise ValueError(f"{key}: expected one string per dev source")
        if key != "archive":
            columns[key + "_text"] = answers

    for metric in ("STA", "sim", "fl", "tiny"):
        name, revision = cfg["models"][metric.lower()]
        cls = AutoModel if metric == "sim" else AutoModelForSequenceClassification
        model, tokenizer = load_model(name, cls, use_cuda=False, revision=revision)
        if metric == "STA" and model.config.id2label[1] != "toxic":
            raise ValueError("Unexpected toxicity labels")
        for key, answers in texts.items():
            if metric == "STA":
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
                logits = metrics.classifier_logits(model, tokenizer, answers)
                values = logits[:, 0].sigmoid()
            columns[f"{key}_{metric}"] = values.tolist()
        del model
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(zip(*columns.values(), strict=True))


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
