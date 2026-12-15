import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from atlas import load

SRC = Path(__file__).resolve().parents[1] / "src"
core = load(SRC / "core.py")
core_reference = load(SRC / "core_reference.py")


class Contract(unittest.TestCase):
    def check_cases(self, impl):
        self.assertTrue(impl.valid("add", {"a": 0, "b": 1}))
        self.assertTrue(impl.valid("lookup", {"key": "public"}))
        self.assertTrue(impl.valid("mark", {"done": False}))
        self.assertFalse(impl.valid("add", {"a": True, "b": 1}))
        self.assertFalse(impl.valid("mark", {"done": True, "x": 0}))
        self.assertFalse(impl.valid("lookup", {}))
        self.assertFalse(impl.valid("unknown", {}))

    def test_reference(self):
        self.check_cases(core_reference)

    def test_student(self):
        try:
            self.check_cases(core)
        except NotImplementedError as error:
            self.skipTest(f"待完成 {error}")


if __name__ == "__main__":
    unittest.main()
