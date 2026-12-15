"""Consistency checks for the published stage tables. No raw traces, GPU or network required."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from atlas import ROOT, directory


def read(week, suffix=""):
    name = "h100" + ("_" + suffix if suffix else "") + ".csv"
    with (directory(week) / "reports" / name).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class Stage(unittest.TestCase):
    def test_links(self):
        html = next(ROOT.glob("LLM_Atlas*.html")).read_text(encoding="utf8")
        data = json.loads(re.search(r'<script id="atlas-data".*?>(.*?)</script>', html, re.S)[1])
        self.assertEqual(len(data["papers"]), 137)
        self.assertEqual(len({w["project"]["id"] for w in data["weeks"]}), 16)
        for w in data["weeks"]:
            project = w["project"]
            week = directory(w["n"])
            self.assertEqual(project["folder"], week.name)
            self.assertTrue((week/project["observation"]["report"]).is_file())
            if project.get("figure"):
                self.assertTrue((week/project["figure"]["file"]).is_file())
        report = ROOT / "reports/stage01.md"
        for link in re.findall(r"\]\(([^)]*)\)", report.read_text(encoding="utf8")):
            if "://" not in link:
                self.assertTrue((report.parent / link).is_file(), link)

    def test_minigpt(self):
        for n, base, extra in [(3, 6, 15), (4, 5, 45)]:
            for label, expected in [("", base), ("extended", extra)]:
                rows = read(n, label)
                self.assertEqual(Counter(r["seed"] for r in rows),
                                 {s:expected for s in ("1337", "2026", "3407")})
                self.assertTrue(all(float(r["peak_mib"]) > 0 for r in rows))

    def test_noise(self):
        variants = read(5, "noise")
        self.assertEqual(len({(r["seed"], r["kind"], r["percent"]) for r in variants}), 27)
        self.assertTrue(all(float(r["format_rate"]) == 1 for r in variants))
        controls = read(5, "bias")
        self.assertEqual(len({(r["seed"], r["mask"], r["target"]) for r in controls}), 18)
        for r in controls:
            self.assertLessEqual(int(r["correct"]) + int(r["copied"]), int(r["formatted"]))

    def test_scoring(self):
        self.assertEqual(len(read(6, "reasoning")), 540)
        self.assertEqual(sum(int(r["correct"]) for r in read(6, "demo") if r["method"]=="sc"), 93)
        caps = read(6, "caps")
        self.assertTrue(all(int(r["max_total"]) == 3*int(r["per_path"]) for r in caps))
        pairs = read(7, "matched")
        self.assertEqual(len(pairs), 6)
        for seed in {r["seed"] for r in pairs}:
            self.assertEqual(len({r["updates"] for r in pairs if r["seed"]==seed}), 1)

    def test_serving_and_retrieval(self):
        self.assertEqual(sum(int(r["samples"]) for r in read(8,"serving")), 600)
        rows = read(8, "position")
        self.assertEqual(len(rows), 450)
        ids = {r["number"] for r in rows}
        self.assertEqual(len(ids), 30)
        for n in [256, 512, 1024, 2048, 4096]:
            for pos in ["head", "middle", "tail"]:
                self.assertEqual({r["number"] for r in rows if int(r["length"])==n and r["position"]==pos}, ids)
        self.assertEqual(sum(int(r["n"]) for r in read(9,"length")), 270)
        self.assertEqual(len(read(9, "bge")), 3)

    def test_applications(self):
        self.assertEqual(len(read(10, "memory")), 80)
        photos = read(11, "classification")
        self.assertEqual(len({r["file"] for r in photos}), 100)
        self.assertTrue(all(r["author"] and r["license"] and r["source"] for r in photos))
        self.assertEqual(sum(r["correct"] == "True" for r in photos), 96)
        retry = read(13, "retry")
        self.assertEqual(sum(r["success"] == "True" for r in retry), 18)
        self.assertTrue(all(int(r["duplicates"]) == 0 for r in retry + read(13,"sandbox")))
        replay = read(15, "replay")
        self.assertEqual(len(replay), 27)
        self.assertTrue(all(int(r["old"]) + int(r["new"]) == 32 for r in replay))


if __name__ == "__main__":
    unittest.main()
