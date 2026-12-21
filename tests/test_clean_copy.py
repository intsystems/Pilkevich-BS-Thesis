from contextlib import chdir, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch
from torch.nn import functional as F
from transformers import (
    BertConfig,
    BertForSequenceClassification,
    BertModel,
    BertTokenizerFast,
    T5Config,
    T5ForConditionalGeneration,
)

from experiments import score, train, verify
from nlp_adapter.train.own_prefix import hypotheses, proxy, reference_ce


class CleanCopyTest(unittest.TestCase):
    def test_group_split(self):
        train_pairs, valid, dev = train.split_data(verify.load_config())
        train_x = {x for x, _ in train_pairs}
        valid_x = {x for x, _ in valid}
        self.assertEqual(
            (len(train_pairs), len(valid), len(valid_x), len(dev)),
            (10015, 1075, 695, 800),
        )
        self.assertFalse(train_x & valid_x)
        self.assertFalse((train_x | valid_x) & set(dev))

    def test_selection_and_dev(self):
        cfg = verify.load_config()
        self.assertEqual(verify.select(cfg), ("cleanCopy_s192__beam6rep2", 109, 137))
        with redirect_stdout(StringIO()):
            results, intervals = verify.compare(cfg, verify.HERE / "dev.tsv")
        for model, q, legacy in (
            ("archive", 0.584490, 0.462439),
            ("mix", 0.630852, 0.491778),
            ("clean_copy", 0.650917, 0.514351),
        ):
            self.assertAlmostEqual(results[model]["Q"], q, places=6)
            self.assertAlmostEqual(results[model]["legacy_product"], legacy, places=6)
        self.assertFalse(
            verify.violations(results["clean_copy"], results["mix"], cfg["selection"])
        )
        np.testing.assert_allclose(
            intervals["mix"], [0.020066, 0.010950, 0.029216], atol=1e-6
        )

    def test_guards(self):
        limits = verify.load_config()["selection"]
        base = dict(
            STA=0.8, sim=0.7, chrF1=0.65, fl=0.8, tiny=0.9, empty=0, low_sim=0.1
        )
        self.assertFalse(
            verify.violations(dict(base, sim=0.69, low_sim=0.11), base, limits)
        )
        for key in verify.GUARDS:
            self.assertEqual(
                verify.violations(
                    dict(base, **{key: base[key] - 0.0101}), base, limits
                ),
                [key],
            )
        self.assertEqual(
            verify.violations(dict(base, empty=1, low_sim=0.111), base, limits),
            ["low_sim", "empty"],
        )

    def test_copy_clean_normalization(self):
        batch = dict(
            labels=torch.tensor([[2, 1, -100], [2, 1, 1]]),
            input_ids=torch.tensor([[2, 1], [0, 1]]),
        )
        logits = torch.randn(2, 3, 4, requires_grad=True)
        loss = reference_ce(logits, batch, 1, 1.0, torch.tensor([1.0, 0.0]))
        per = F.cross_entropy(logits.transpose(1, 2), batch["labels"], reduction="none")
        expected = (per[0, 0] * 2 + per[0, 1] + per[1].sum() * 0.1) / 3.3
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertEqual(logits.grad[0, 2].abs().sum(), 0)

    def test_probability_projection(self):
        teacher = (
            BertForSequenceClassification(
                BertConfig(
                    vocab_size=9,
                    hidden_size=8,
                    num_hidden_layers=1,
                    num_attention_heads=2,
                    intermediate_size=16,
                )
            )
            .eval()
            .requires_grad_(False)
        )
        adapter = torch.nn.Linear(9, 8).requires_grad_(False)
        z = torch.randn(2, 3, 9, requires_grad=True)
        mask = torch.ones((2, 3), dtype=torch.long)
        a = proxy(z, adapter, teacher, mask)
        torch.testing.assert_close(a, proxy(z + 5, adapter, teacher, mask))
        a[:, 1].mean().backward()
        self.assertGreater(z.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_end_to_end(self):
        cfg = verify.load_config()
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.manual_seed(42)
        torch.set_num_threads(1)
        with TemporaryDirectory() as td, chdir(td), redirect_stdout(StringIO()):
            data = Path("data/input")
            data.mkdir(parents=True)
            header = (
                "toxic_comment\tneutral_comment1\tneutral_comment2\tneutral_comment3\n"
            )
            (data / "train.tsv").write_text(
                header + "cat\tred\tcat\t\ndog\tblue\t\t\nred\tcat\t\t\nblue\tdog\t\t\n"
            )
            (data / "dev.tsv").write_text(
                header + "red dog\tblue\t\t\nblue cat\tred\t\t\n"
            )
            verify.ORIGINAL.parent.mkdir()
            verify.ORIGINAL.write_text("red\nblue\n")
            vocab = Path("vocab.txt")
            vocab.write_text(
                "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ncat\ndog\nred\nblue\n"
            )
            tok = BertTokenizerFast(vocab_file=str(vocab), model_max_length=32)
            bert = BertConfig(
                vocab_size=9,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                id2label={0: "neutral", 1: "toxic"},
            )
            generator = T5ForConditionalGeneration(
                T5Config(
                    vocab_size=9,
                    d_model=8,
                    d_ff=16,
                    num_layers=1,
                    num_heads=2,
                    d_kv=4,
                    decoder_start_token_id=0,
                    eos_token_id=3,
                    pad_token_id=0,
                )
            )
            for key in cfg["models"]:
                path = Path("models") / key
                tok.save_pretrained(path)
                if key == "rut5":
                    net = generator
                    conf = path / "tokenizer_config.json"
                    conf.write_text(
                        json.dumps(
                            dict(
                                json.loads(conf.read_text()),
                                model_input_names=["input_ids", "attention_mask"],
                            )
                        )
                    )
                else:
                    net = (
                        BertModel(bert)
                        if key == "sim"
                        else BertForSequenceClassification(bert)
                    )
                net.save_pretrained(path)
                cfg["models"][key] = [str(path), None]
            cfg.update(
                batch_size=2,
                pretrain_steps=1,
                model_steps=1,
                adapter_steps=1,
                warmup_steps=1,
                validation_fraction=0.5,
            )
            cfg["generation"]["max_new_tokens"] = 3
            for stage in cfg["stages"]:
                stage["cycles"] = 1
            batch = tok(["cat", "dog"], return_tensors="pt")
            generated, texts = hypotheses(generator, tok, batch, cfg["generation"], 2)
            self.assertEqual(len(texts), 4)
            self.assertTrue(
                torch.equal(
                    generated["input_ids"], batch["input_ids"].repeat_interleave(2, 0)
                )
            )
            self.assertTrue(
                torch.equal(
                    generated["labels"].ne(-100), generated["decoder_attention_mask"]
                )
            )
            run = Path("run")
            train.run(cfg, run, "cpu")
            for folder in ("mix_s96", "cleanCopy_s192"):
                self.assertEqual(
                    len(json.loads((run / folder / "dev.json").read_text())), 2
                )
                self.assertTrue((run / folder / "model.safetensors").exists())
            self.assertEqual(
                json.loads((run / "cleanCopy_s192/decode.json").read_text())[
                    "num_beams"
                ],
                6,
            )
            score.rescore(cfg, run, Path("scores.tsv"))
            cfg["selection"]["bootstrap_samples"] = 10
            result, _ = verify.compare(cfg, Path("scores.tsv"))
            self.assertTrue(np.isfinite(result["clean_copy"]["Q"]))
