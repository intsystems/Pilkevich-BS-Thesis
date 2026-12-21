"""Replay the three training stages of the selected single-generator method."""

import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    T5ForConditionalGeneration,
)

from experiments.verify import load_config
from nlp_adapter.train.model import LinearAdapter
from nlp_adapter.train.own_prefix import generator_loss, hypotheses, proxy


def split_data(config):
    with open("data/input/train.tsv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    with open("data/input/dev.tsv", encoding="utf-8", newline="") as f:
        dev = [r["toxic_comment"] for r in csv.DictReader(f, delimiter="\t")]
    sources = sorted({row["toxic_comment"] for row in rows})
    if set(sources).intersection(dev):
        raise ValueError("train/dev source overlap")
    val = set(
        random.Random(config["split_seed"]).sample(
            sources, round(len(sources) * config["validation_fraction"])
        )
    )
    train, heldout = [], []
    for row in rows:
        src = row["toxic_comment"]
        for j in (1, 2, 3):
            ref = row[f"neutral_comment{j}"]
            if ref:
                (heldout if src in val else train).append((src, ref))
    return train, heldout, dev


def batches(size, bs, seed):
    if size < bs:
        raise ValueError("Not enough training pairs")
    rng = random.Random(seed)
    order = list(range(size))
    while True:
        rng.shuffle(order)
        for start in range(0, size - bs + 1, bs):
            yield order[start : start + bs]


def run(cfg, output, device):
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(cfg, indent=2))
    train, val, dev = split_data(cfg)
    seed, bs = cfg["seed"], cfg["batch_size"]
    gpu = device == "cuda"
    torch.manual_seed(seed)
    base, revision = cfg["models"]["rut5"]
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision, use_fast=True)
    model = T5ForConditionalGeneration.from_pretrained(base, revision=revision).to(
        device
    )
    name, revision = cfg["models"]["sta"]
    teacher_tok = AutoTokenizer.from_pretrained(name, revision=revision)
    teacher = AutoModelForSequenceClassification.from_pretrained(
        name, revision=revision
    ).to(device)
    teacher.eval().requires_grad_(False)
    if not tokenizer.is_fast or tokenizer.pad_token_id != 0:
        raise ValueError("Expected the fast ruT5 tokenizer with padding ID 0")
    if teacher.config.id2label[1] != "toxic":
        raise ValueError("Unexpected toxicity labels")

    @torch.no_grad()
    def classify(texts):
        scores = []
        for i in range(0, len(texts), bs):
            inputs = teacher_tok(
                texts[i : i + bs],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            scores.append(teacher(**inputs).logits.float().log_softmax(-1))
        return torch.cat(scores)

    unique = list(dict.fromkeys(t for pair in train for t in pair))
    tokens = dict(
        zip(unique, map(torch.tensor, tokenizer(unique).input_ids), strict=True)
    )
    text_ids = {text: i for i, text in enumerate(unique)}
    neutral = classify(unique)[[text_ids[y] for _, y in train], 0].exp()

    def batch(indices):
        x, y = zip(*[(tokens[train[i][0]], tokens[train[i][1]]) for i in indices])
        src = pad_sequence(x, batch_first=True, padding_value=0).to(device)
        labels = pad_sequence(y, batch_first=True, padding_value=-100).to(device)
        return dict(
            input_ids=src,
            attention_mask=src.ne(0),
            labels=labels,
            decoder_attention_mask=labels.ne(-100),
        )

    def optimizer(module, rate):
        return torch.optim.AdamW(
            module.parameters(), lr=rate, weight_decay=cfg["weight_decay"], fused=gpu
        )

    def update(indices, opt, phase):
        opt.zero_grad(set_to_none=True)
        data = batch(indices)
        if phase != "pretrain":
            with torch.autocast(device, dtype=torch.bfloat16, enabled=gpu):
                own, texts = hypotheses(
                    model, tokenizer, data, cfg["generation"], cfg["candidates"]
                )
            if phase == "adapter":
                target = classify(texts)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=gpu):
            if phase == "pretrain":
                loss = model(**data, use_cache=False).loss
            elif phase == "adapter":
                logits = model(**own, use_cache=False).logits
                logp = proxy(logits, adapter, teacher, own["decoder_attention_mask"])
                loss = F.kl_div(logp, target, log_target=True, reduction="batchmean")
            else:
                loss = generator_loss(
                    model,
                    adapter,
                    teacher,
                    data,
                    own,
                    stage,
                    cfg["tp_weight"],
                    neutral[indices],
                )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {phase} loss")
        loss.backward()
        opt.step()

    model.train()
    pre = optimizer(model, cfg["pretrain_lr"])
    for idx in islice(batches(len(train), bs, seed), cfg["pretrain_steps"]):
        update(idx, pre, "pretrain")
    del pre
    model.zero_grad(set_to_none=True)
    torch.manual_seed(seed + 1)
    adapter = LinearAdapter(model.config.vocab_size, teacher.config.hidden_size).to(
        device
    )
    model.eval().requires_grad_(False)
    warm = optimizer(adapter, cfg["warmup_lr"])
    for idx in islice(batches(len(train), bs, seed + 2), cfg["warmup_steps"]):
        update(idx, warm, "adapter")
    del warm
    # Keep weights and batch order across stages, reset AdamW state at each boundary.
    stream = batches(len(train), bs, seed + 4)
    completed = 0
    for stage in cfg["stages"]:
        opt = optimizer(model, stage["model_lr"])
        adapt = optimizer(adapter, stage["adapter_lr"])
        torch.manual_seed(seed + 3 + completed)
        for cycle in range(stage["cycles"]):
            model.requires_grad_(True)
            adapter.eval().requires_grad_(False)
            for _ in range(cfg["model_steps"]):
                update(next(stream), opt, "model")
            model.eval().requires_grad_(False)
            adapter.train().requires_grad_(True)
            for _ in range(cfg["adapter_steps"]):
                update(next(stream), adapt, "adapter")
            print(stage["name"], cycle + 1, "/", stage["cycles"], flush=True)
        completed += stage["cycles"]
        del opt, adapt
        if stage["name"] == "own":
            continue
        dest = output / stage["name"]
        model.save_pretrained(dest)
        tokenizer.save_pretrained(dest)
        torch.save(adapter.state_dict(), dest / "adapter.pt")
        params = dict(cfg["generation"], bad_words_ids=[[tokenizer.unk_token_id]])
        if stage["name"] == "cleanCopy_s192":
            params.update(cfg["final_generation"])
        (dest / "decode.json").write_text(json.dumps(params, indent=2))
        for split, sources in (
            ("validation", list(dict.fromkeys(x for x, _ in val))),
            ("dev", dev),
        ):
            predictions = []
            with (
                torch.inference_mode(),
                torch.autocast(device, dtype=torch.bfloat16, enabled=gpu),
            ):
                for i in range(0, len(sources), bs):
                    inputs = tokenizer(
                        sources[i : i + bs], return_tensors="pt", padding=True
                    ).to(device)
                    ids = model.generate(**inputs, **params)
                    predictions.extend(
                        tokenizer.batch_decode(ids, skip_special_tokens=True)
                    )
            if len(predictions) != len(sources):
                raise ValueError("Expected one answer per input")
            (dest / f"{split}.json").write_text(
                json.dumps(predictions, ensure_ascii=False), encoding="utf-8"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("clean-copy-run"))
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        parser.error("Select one BF16 GPU with CUDA_VISIBLE_DEVICES")
    run(load_config(), args.output, "cuda")
