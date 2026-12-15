import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sandbox_qwen import decode, planned, simulate, retry_audit


class SandboxTests(unittest.TestCase):
    def run_case(self, decide):
        with tempfile.TemporaryDirectory() as tmp:
            return simulate(Path(tmp) / "lab.sqlite", 3, "test", decide)

    def test_six_steps_and_retry(self):
        def actions(i, h, past):
            if not h:
                return "{}"
            if len(h) == 1:
                return '{"tool":"mark","args":{"done":true}}'
            result = planned(i, past)
            if result["tool"] == "add":
                result["args"] = dict(a=7, b=i)
            return json.dumps(result)
        r = self.run_case(actions)
        self.assertTrue(r["timeout"] and r["success"])
        self.assertEqual((r["steps"], r["rejected"], r["duplicates"]), (6, 2, 0))

    def test_policy_retry(self):
        def decide(i, history, previous):
            return json.dumps(planned(i, previous if len(history) < 3 else []))
        case = self.run_case(decide)
        self.assertFalse(case["success"])
        case["mode"] = "agent"
        audit, = retry_audit([case])
        self.assertTrue(audit["success"])
        self.assertEqual(audit["steps"], 4)

    def test_schema(self):
        for raw in ['null', '[]', '{"tool":"add","args":{"a":true,"b":1}}',
                    '{"tool":"add","args":{"a":2,"a":4,"b":1}}', '{"tool":"other","args":{}}']:
            with self.assertRaises(ValueError):
                decode(raw)

    def test_no_bypass(self):
        r = self.run_case(lambda *_: '{"tool":"mark","args":{"done":true}}')
        self.assertFalse(r["timeout"] or r["success"])
        self.assertEqual(r["rejected"], 6)


if __name__ == "__main__":
    unittest.main()
