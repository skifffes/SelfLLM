"""Stage two checks use toy inputs and published results, never a live final evaluation."""
from pathlib import Path
import csv
import json
import math
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from atlas import ROOT, directory
from stage2.batching import simulate, workload
from stage2.final_eval import LOCK, SCORE, digest, fingerprint
from stage2.preference import dpo, example_set
from stage2.process_reward import credit, grade, problems
from stage2.revisions import data, external
from stage2.run import jobs
from stage2.search import cases, split, parse
from stage2.systems import vault
from stage2.vision import sequences


class Design(unittest.TestCase):
    def test_queue(self):
        plans=[j for phase in ("scaling","core","systems","regularization","ablation","followup","diversity","order") for j in jobs(phase)]
        self.assertEqual(len(plans),len(set(j[0] for j in plans)))
        self.assertEqual(len(list(jobs("scaling"))),27)
        for _,cmd,_ in plans:
            self.assertTrue((ROOT/"stage2"/(cmd[0]+".py")).exists())

    def test_pairs(self):
        a,b,tests=example_set()
        self.assertEqual((len(a),len(b)),(1000,1000))
        self.assertTrue(all(x["answer"]!=x["rejected"] for x in b))
        new={x["answer"] for x in b}
        self.assertTrue(all(x["answer"] not in new for group in tests.values() for x in group))

    def test_extensions(self):
        from stage2.extensions import varied,supervised
        train, repair, tests=example_set()
        mixed, all_tests=varied(repair,tests)
        self.assertEqual(len(mixed),1000)
        self.assertEqual(len(all_tests["fresh"]),100)
        self.assertEqual(sum(a==b for a,b in zip(mixed,repair)),250)
        self.assertEqual([(a["answer"],a["rejected"]) for a in repair],
                         [(a["answer"],a["rejected"]) for a in mixed])
        known={r["answer"] for r in train+repair+tests["original"]+tests["shifted"]}
        self.assertTrue(all(r["answer"] not in known for r in all_tests["fresh"]))
        from stage2.order import swap, label
        for split in ("shifted","fresh"):
            for item in all_tests[split]:
                swapped=swap(item,split)
                self.assertNotEqual(swapped["prompt"],item["prompt"])
                self.assertEqual(item,swap(swapped,split))
                self.assertEqual(label(item["answer"],swapped),"correct")
        warm=set(supervised())
        self.assertEqual(len(warm),1000)
        for seed in [1337,2026,3407]:
            a,b=problems(seed)
            self.assertTrue(warm.isdisjoint(a+b))

    def test_dpo(self):
        import torch
        x=torch.tensor(-3.,requires_grad=True)
        y=torch.tensor(-4.,requires_grad=True)
        loss,gap=dpo(x,y,-3.,-4.,.1)
        self.assertEqual(float(gap.detach()),0.)
        self.assertAlmostEqual(loss.item(),math.log(2),places=6)
        loss.backward()
        self.assertAlmostEqual(x.grad.item(),-.05,places=6)
        self.assertAlmostEqual(y.grad.item(),.05,places=6)

    def test_search(self):
        items=list(cases())
        self.assertEqual(len(set(r[3] for r in items)),120)
        for group,i,level,text,answer in items:
            sub,expected,template=split(text)
            self.assertIsInstance(expected,int)
            self.assertEqual(template.count("{}"),1)
            self.assertNotIn("{",template.format(expected))
        self.assertEqual(parse("-22",3,64),-22)
        self.assertIsNone(parse("22",64,64))
        self.assertIsNone(parse("22 or 33",5,64))
        with self.assertRaises(ValueError):
            split("bad input")

    def test_credit(self):
        scores=grade((100,22,4),"123,118")
        self.assertEqual(credit(scores,"outcome"),1)
        self.assertEqual(credit(scores,"process"),.5)
        self.assertEqual(grade((100,22,4),"122,118")["both"],1)
        self.assertFalse(grade((100,22,4),"122,118,42")["valid"])
        for seed in [1337,2026,3407]:
            train,test=problems(seed)
            self.assertTrue(set(train).isdisjoint(test))
            self.assertEqual(test,problems(1337)[1])

    def test_simulation(self):
        self.assertEqual(simulate(workload(),1,False),simulate(workload(),1,True))
        for mode in [True,False]:
            _,cases=simulate(workload(),8,mode)
            self.assertTrue(all(0<=first<=total for first,total in cases))
            self.assertEqual(len(cases),120)

    def test_video(self):
        seq=list(sequences())
        self.assertEqual(len(seq),10)
        self.assertTrue(all(len(set(r["group"] for r in triple))==3 for triple in seq))
        self.assertEqual(len({r["sha256"] for triple in seq for r in triple}),30)
        self.assertTrue(all(r["author"] and r["license"] for triple in seq for r in triple))

    def test_vault(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows=list(vault(Path(tmp)/"vault.sqlite"))
            self.assertEqual(len(rows),20)
            self.assertEqual(sum(r[1] is None for r in rows),10)

    def test_revisions(self):
        a,b,groups=data(1337)
        self.assertEqual(len(set(dict(a)) & set(dict(b))),256)
        self.assertTrue(all(dict(a)[key]!=new for key,new in groups["changed"]))
        self.assertFalse(set(dict(groups["unseen"])) & (set(dict(a))|set(dict(b))))
        db=sqlite3.connect(":memory:")
        try:
            result=external(db,a,b,groups)
            self.assertEqual(sum(x["correct"] for x in result),768)
            self.assertEqual(sum(x["absent"] for x in result),128)
        finally:
            db.close()

    def test_frozen_record(self):
        lock=json.loads(LOCK.read_text(encoding="utf8"))
        result=json.loads(SCORE.read_text(encoding="utf8"))
        self.assertEqual(lock["files"],fingerprint())
        self.assertEqual(result["lock_sha256"],digest(LOCK.read_text(encoding="utf8").encode()))
        self.assertEqual(result["version"],lock["winner"])
        self.assertEqual((result["attempts"],result["n"],result["restored"]),(1,30,0))
        self.assertLessEqual(result["words"],lock["budget"])


if __name__=="__main__":
    unittest.main()
