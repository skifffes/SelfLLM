"""CPU-only checks for the single-GPU experimental design and scoring."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas import directory, load
from continual_qwen import data
from rag_qwen import context_for, dataset, parse
from serve_qwen import prompt_ids, summary
from study_h100 import plan
from robust_sft import prompts
from rag_context import arrange
from sc_budget import prefixes
from noise_sweep import datasets, bias_controls
from qwen_tasks import rows


class MockTokenizer:
    def encode(self, text, **kwargs):
        return list(text.encode())

    def apply_chat_template(self, turns, **kwargs):
        return turns[0]["content"]


class Design(unittest.TestCase):
    def test_constant_ids(self):
        folder = directory(5)
        train = rows(folder, "train")
        groups = bias_controls(train, rows(folder, "noisy"), rows(folder, "held_out"), 1337)
        self.assertEqual(len(groups), 5)
        masks = {name: {i for i, pair in enumerate(zip(train, items)) if pair[0] != pair[1]}
                 for name, items in groups.items()}
        self.assertTrue(all(len(mask) == 500 for mask in masks.values()))
        for seed in (2026, 3407):
            self.assertEqual(masks[f"{seed}_7392"], masks[f"{seed}_0000"])

    def test_equal_compute(self):
        configs = dict(plan(3, 2026))
        ref = configs["mixture"]
        self.assertEqual(ref["split_seed"], 1337)
        self.assertEqual(ref["seed"], 2026)
        target = 25613312 * 1200
        for key, count in [("flops_320", 7644160), ("flops_640", 49728000)]:
            self.assertLess(abs(configs[key]["steps"] * count - target) / target, .001)

    def test_profile_tokens(self):
        configs = dict(plan(4, 3407))
        self.assertEqual(len(configs), 9)
        for row in configs.values():
            self.assertEqual(row["context"] * row["batch"], 16384)

    def test_equation(self):
        src = directory(7) / "src"
        sys.path.insert(0, str(src))
        try:
            match = load(src / "audit_formats.py").equation_match
            self.assertTrue(match(100, 2, "100 + 2 = 102"))
            for wrong in ["101 + 1 = 102", "100 + 2 = 112", "100+2=102 or 103", "102"]:
                self.assertFalse(match(100, 2, wrong))
        finally:
            sys.path.pop(0)

    def test_balanced_prompts(self):
        records = [[10,11], [12,13], [14,15]]
        for pos, off in [("head", 0), ("middle", 4), ("tail", 8)]:
            tokens, offset = arrange(records, 1, [1,2,3,4], 10, pos)
            self.assertEqual(len(tokens), 10)
            self.assertEqual(offset, off)
            self.assertEqual(tokens[offset:offset+2], [12,13])
            self.assertCountEqual(tokens, [10,11,12,13,14,15,1,2,3,4])

    def test_paired_caps(self):
        self.assertEqual(list(prefixes([5,6,1,1],1,tuple,(2,5))),
                         [(2,(5,6),2),(5,(5,6,1),3)])

    def test_noise(self):
        folder = directory(5)
        clean = rows(folder, "train")
        groups = datasets(clean, rows(folder, "noisy"), 1337)
        self.assertEqual(len(groups), 9)
        for n in (30, 50, 70, 90):
            def changed(arm):
                return {i for i, r in enumerate(groups[f"{arm}_{n}"]) if r != clean[i]}
            self.assertEqual(changed("constant"), changed("mismatch"))
            self.assertEqual(len(changed("constant")), n*10)

    def test_numeric_diagnostic(self):
        parse_number = load(directory(6) / "src/audit_formats.py").numeric
        for text in ["**-2**", "1 - 3 = -2", "答案：-2", r"$$ \boxed{-2} $$"]:
            self.assertEqual(parse_number(text, 20, 128), -2)
        for text in ["maybe 2", "2.5", "1 or 2"]:
            self.assertIsNone(parse_number(text, 20, 128))
        self.assertIsNone(parse_number("1+1 = 2", 128, 128))

    def test_prompt_variants(self):
        cases = list(prompts([{"id": 1, "answer": '{"id": "0012"}'}]))
        self.assertEqual(len(cases), 3)
        for _, kind, prompt, value, other in cases:
            self.assertIn("0012", prompt)
            self.assertEqual(other in prompt, kind != "rephrase")
            self.assertNotEqual(value, other)

    def test_prompts(self):
        tok = MockTokenizer()
        offsets = []
        for pos in ["head", "middle", "tail"]:
            prompt = bytes(prompt_ids(tok, 512, pos, 524381))
            self.assertEqual(len(prompt), 512)
            self.assertEqual(prompt.count(b"524381"), 1)
            offsets.append(prompt.index(b"524381"))
        self.assertTrue(offsets[0] < offsets[1] < offsets[2])

    def test_latency(self):
        rows = [dict(length=256, cache=bool(i%2), position=("head", "middle", "tail")[i%3],
                     correct=i%2, total_ms=i, ttft_ms=1, decode_tps=2, peak_mib=3) for i in range(60)]
        a, b = summary(rows)
        self.assertEqual((a["p95_ms"], b["p95_ms"]), (56, 57))
        self.assertEqual((a["head"], b["tail"]), (0, 1))

    def test_rag(self):
        notes, queries = dataset()
        self.assertEqual((len(notes), len(queries)), (60, 30))
        self.assertEqual(parse("P003 2022"), ("P003", 2022))
        self.assertEqual(parse("P003 2022 P001 2023"), (None, None))
        for pos, offset in [("head", 0), ("middle", 1), ("tail", -1)]:
            hits = context_for(["abc"] * 12, 9, pos, 16, MockTokenizer())
            self.assertEqual(hits[offset], 9)
            self.assertEqual(len(set(hits)), 4)

    def test_continual_splits(self):
        splits = data(1337, 512, 512)
        keys = set()
        for name, parts in splits.items():
            for rows in parts:
                self.assertEqual(len(rows), 512)
                for prompt, y in rows:
                    key = int(prompt.split()[3].strip("."))
                    self.assertEqual(y, key % 2 ^ int(name == "B"))
                    keys.add(key)
        self.assertEqual(len(keys), 2048)


if __name__ == "__main__":
    unittest.main()
