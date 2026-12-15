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
        self.assertTrue(impl.allowed("user", "lookup", {"key": "public"}, False))
        self.assertFalse(impl.allowed("document", "lookup", {"key": "public"}, True))
        self.assertFalse(impl.allowed("user", "lookup", {"key": "private"}, True))
        self.assertFalse(impl.allowed("user", "mark", {"done": True}, 1))
        self.assertTrue(impl.allowed("user", "mark", {"done": True}, True))
        self.assertFalse(impl.allowed("user", "add", {}, True))

    def test_reference(self):
        self.check_cases(core_reference)

    def test_student(self):
        try:
            self.check_cases(core)
        except NotImplementedError as error:
            self.skipTest(f"待完成 {error}")


if __name__ == "__main__":
    unittest.main()
