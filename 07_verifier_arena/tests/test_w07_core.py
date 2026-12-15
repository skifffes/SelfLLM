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
        self.assertTrue(impl.verify(1, -3, " -2 "))
        for bad in ("02", "2.0", "2 or 3", "answer: 2", "2\n2", True, None, "２"):
            self.assertFalse(impl.verify(1, 1, bad))
        self.assertTrue(impl.verify(0, 0, "0"))

    def test_reference(self):
        self.check_cases(core_reference)

    def test_student(self):
        try:
            self.check_cases(core)
        except NotImplementedError as error:
            self.skipTest(f"待完成 {error}")


if __name__ == "__main__":
    unittest.main()
