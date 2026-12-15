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
        self.assertEqual(impl.vote([2, 1, 1]), 1)
        self.assertEqual(impl.vote([3, 1, 1, 3]), 3)
        self.assertEqual(impl.vote([0, None]), 0)
        self.assertIsNone(impl.vote([None, None]))
        self.assertIsNone(impl.vote([]))

    def test_reference(self):
        self.check_cases(core_reference)

    def test_student(self):
        try:
            self.check_cases(core)
        except NotImplementedError as error:
            self.skipTest(f"待完成 {error}")


if __name__ == "__main__":
    unittest.main()
