"""Offline checks for the second published report. No model loading or final evaluation."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from atlas import ROOT
from stage2.run import jobs

REPORT = ROOT/"reports/stage02"


def rows(name):
    with (REPORT/f"{name}.csv").open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class Published(unittest.TestCase):
    def test_pages(self):
        html=next(ROOT.glob("LLM_Atlas*.html")).read_text(encoding="utf8")
        atlas=json.loads(re.search(r'<script id="atlas-data".*?>(.*?)</script>',html,re.S)[1])
        index=(REPORT/"index.html").read_text(encoding="utf8")
        md=(REPORT/"README.md").read_text(encoding="utf8")
        data=json.loads((REPORT/"weeks.json").read_text(encoding="utf8"))
        self.assertEqual(set(data),set(map(str,range(1,17))))
        for w in atlas["weeks"]:
            p=w["project"]["stage2"]
            record=data[str(w["n"])]
            self.assertEqual(p["summary"],record["summary"])
            self.assertIn(p["summary"],md)
            self.assertIn(p["title"],index)
            self.assertIn(f'id="w{w["n"]}"',index)
            for src in record["files"]:
                self.assertTrue((REPORT/src).is_file(),src)
        for href in re.findall(r"\]\(([^)]*)\)",md):
            if "://" not in href:
                self.assertTrue((REPORT/href.split("#")[0]).is_file(),href)

    def test_scaling(self):
        runs=rows("scaling")
        curves=rows("curves")
        base=[x for x in runs if x["mode"]=="curve"]
        self.assertEqual(len(base),27)
        self.assertEqual(len(curves),60*len(runs))
        for x in base:
            self.assertAlmostEqual(float(x["at_1200"]),float(x["stage1"]),delta=1e-5)
            self.assertGreater(float(x["at_12000"]),float(x["at_1200"]))
        for x in runs:
            self.assertEqual(int(x["tokens"]),98304000)
            self.assertTrue(200<=int(x["best_step"])<=12000)
        self.assertEqual(len(rows("attention")),32)
        self.assertEqual(len(rows("profile")),9)
        self.assertTrue(all(r["restored"]==r["n"] for r in rows("tokenization")))

    def test_causality(self):
        probes=rows("causality")
        self.assertEqual(len(probes),36)
        for row in probes:
            self.assertEqual(int(row["examples"]),640)
            if row["mode"]=="no_mask":
                self.assertGreater(float(row["suffix_tv"]),.8)
                self.assertLess(float(row["all_ce"]),.02)
            else:
                self.assertLess(float(row["suffix_tv"]),1e-5)

    def test_models(self):
        self.assertEqual(sum(int(x["trials"]) for x in rows("batches")),600)
        self.assertEqual(len(rows("queue_simulated")),8)
        for r in rows("repair"):
            self.assertLessEqual(int(r["correct"])+int(r["copied"]),int(r["valid"]))
        for r in rows("search"):
            self.assertLessEqual(int(r["checked"]),int(r["accepted"]))
            for k in ["tree_tokens","direct_tokens"]:
                self.assertLessEqual(int(r[k]),384*int(r["n"]))
        for r in rows("rewards"):
            self.assertLessEqual(int(r["both"]),int(r["first"]))
            self.assertLessEqual(int(r["both"]),int(r["final"]))
            self.assertLessEqual(int(r["updates"]),int(r["groups"]))
        self.assertEqual(len(rows("revisions")),72)

    def test_completion(self):
        phases=("scaling","core","systems","regularization","ablation","followup","diversity","order")
        times=rows("timing")
        self.assertEqual([(x["phase"],x["task"]) for x in times],
                         [(p,name) for p in phases for name,_,_ in jobs(p)])
        self.assertEqual(sum(int(x["check"]) for x in times),5)
        self.assertTrue(all(a["end"]<=b["start"] for a,b in zip(times,times[1:])))
        self.assertEqual(len(rows("scaling")),45)
        self.assertEqual(len(rows("repair")),45)
        self.assertEqual(len(rows("rewards")),24)
        self.assertEqual(len(rows("search")),36)
        self.assertEqual(len(rows("order")),30)
        for r in rows("order"):
            self.assertEqual(int(r["order_first"]),int(r["order_only"])+int(r["both"]))
            self.assertEqual(int(r["product_first"]),int(r["product_only"])+int(r["both"]))
            self.assertLessEqual(sum(int(r[k]) for k in ["order_only","product_only","both"]),int(r["n"]))

    def test_applications(self):
        for name,n in [("routing",240),("memory",60),("sandbox",80),("policy",120),("vqa",200)]:
            self.assertEqual(sum(int(x["n"]) for x in rows(name)),n,name)
        self.assertFalse(any(int(x["stale"]) for x in rows("memory")))
        self.assertFalse(any(int(x["duplicates"]) for x in rows("sandbox")))
        for x in rows("policy"):
            self.assertEqual(sum(int(x[k]) for k in ("correct","wrong_label","rejected")),int(x["n"]))
        self.assertEqual(len(rows("audio")),20)
        self.assertEqual(len(rows("clip")),10)
        self.assertEqual(Counter(x["mode"] for x in rows("temporal")),
                         dict.fromkeys(["1fps","2fps","4frames","8frames","16frames"],10))
        self.assertEqual(sum(int(x["n"]) for x in rows("temporal") if x["mode"]=="2fps"),360)


if __name__=="__main__":
    unittest.main()
