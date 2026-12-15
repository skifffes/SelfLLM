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
        rows = [dict(id=i, correct=c, cost=k, violations=v)
                for i, c, k, v in [(0, 8, 3, 0), (1, 9, 3, 1), (2, 8, 2, 0), (3, 10, 7, 0)]]
        self.assertEqual(impl.select(rows, 4), 2)
        self.assertEqual(impl.select(rows, 7), 3)
        self.assertIsNone(impl.select(rows, 1))
        self.assertIsNone(impl.select([], 3))

    def test_reference(self):
        self.check_cases(core_reference)

    def test_student(self):
        try:
            self.check_cases(core)
        except NotImplementedError as error:
            self.skipTest(f"待完成 {error}")


if __name__ == "__main__":
    unittest.main()
