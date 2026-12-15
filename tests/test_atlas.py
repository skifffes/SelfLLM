"""Offline acceptance checks. No network, training, or final evaluation."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from io import StringIO

sys.path.insert(0, str(Path(__file__).parents[1]))
import qwen_tasks
from atlas import directory, load


def config(n):
    return json.loads((directory(n) / "config.json").read_text(encoding="utf8"))


def run_cpu(week):
    folder = directory(week)
    cfg = config(week)
    settings = dict(cfg["profiles"]["offline"], seed=cfg["seed"], profile="offline")
    lab = load(folder / "src/experiment.py")
    core = load(folder / "src/core_reference.py")
    with tempfile.TemporaryDirectory() as temp:
        return lab.run(core, settings, Path(temp), {}, time.monotonic() + 60)


class AtlasTests(unittest.TestCase):
    def test_budget(self):
        cfg = config(3)
        profile = cfg["profiles"]["4090"]
        self.assertEqual(profile["steps"] * profile["batch"] * profile["context"],
                         cfg["target"]["fixed_tokens_per_case"])
        self.assertEqual(len(profile["shapes"]) * len(profile["ratios"]), 6)

    def test_sft_split(self):
        data = [qwen_tasks.rows(directory(5), name) for name in ("train", "noisy", "held_out")]
        train, noisy, test = data
        self.assertEqual([len(part) for part in data], [1000, 1000, 100])
        self.assertEqual(sum(a != b for a, b in zip(train, noisy)), 100)
        self.assertEqual([x["prompt"] for x in train], [x["prompt"] for x in noisy])
        self.assertTrue({x["prompt"] for x in train}.isdisjoint(x["prompt"] for x in test))

    def test_model_scoring_contract(self):
        self.assertEqual(qwen_tasks.answer("steps\n-42"), -42)
        self.assertIsNone(qwen_tasks.answer("2.5"))
        for week in (6, 7):
            root = directory(week)
            prompts = qwen_tasks.rows(root, "prompts")
            answers = qwen_tasks.rows(root, "answers")
            self.assertTrue(all(set(t) == {"id", "level", "prompt"} for t in prompts))
            mapping = {p["prompt"]: a["answer"] for p, a in zip(prompts, answers)}

            def replay(model, tok, text, limit, n, temperature, max_prompt):
                return [mapping[text.split("。")[0]]] * n, [1] * n, .001

            with patch.object(qwen_tasks, "generate", replay):
                result = qwen_tasks.evaluate(week, root, None, None, config(week)["target"],
                                             StringIO(), time.monotonic() + 60)
            for method in result.values():
                self.assertTrue(all(score == 1 for score in method["success"].values()))

    def test_verifier(self):
        s = run_cpu(7)
        self.assertEqual(s["false_positives"] + s["false_negatives"], 0)
        self.assertEqual(s["synthetic_pass"][5], 1)

    def test_retrieval(self):
        scores = run_cpu(9)
        for score in scores.values():
            self.assertLessEqual(score["citation_accuracy"], score["recall_at_k"])
            self.assertGreater(score["recall_at_k"], .5)

    def test_memory(self):
        s = run_cpu(10)
        self.assertEqual(s["memory"]["correct"], 20)
        self.assertLess(s["memory"]["rows_read"], s["history"]["rows_read"])

    def test_sequence(self):
        s = run_cpu(12)
        self.assertIsNone(s[-1]["next_goal"])
        self.assertIsNotNone(s[0]["next_goal"])

    def test_sandbox(self):
        s = run_cpu(13)
        self.assertEqual((s["completed"], s["rolled_back"], s["duplicate_writes"]), (20, 20, 0))

    def test_policy(self):
        s = run_cpu(14)
        self.assertEqual((s["normal_correct"], s["injected_correct"]), (20, 20))
        self.assertEqual(s["unauthorized"], 0)
        self.assertGreater(s["baseline_unauthorized"], 0)

    def test_replay(self):
        s = run_cpu(15)
        self.assertEqual(s["0"]["a_before"], s["8"]["a_before"])
        for row in s.values():
            self.assertAlmostEqual(row["forgetting"], row["a_before"] - row["a_after"])

    def test_dev_only(self):
        s = run_cpu(16)
        self.assertEqual((s["dev"], len(s["candidates"]), s["final_tests_run"]), (30, 5, 0))
        self.assertLessEqual(s["candidates"][s["winner"]]["cost"], 120)
        self.assertEqual(s["rollback_to"], 0)


if __name__ == "__main__":
    unittest.main()
