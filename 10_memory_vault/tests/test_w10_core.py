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
        history = [(2, "new", 5), (1, "old", None)]
        self.assertEqual(impl.current(history, 4), "new")
        self.assertIsNone(impl.current(history, 5))
        self.assertIsNone(impl.current(history + [(3, None, None)], 3))
        self.assertIsNone(impl.current([], 0))

    def test_reference(self):
        self.check_cases(core_reference)

    def test_student(self):
        try:
            self.check_cases(core)
        except NotImplementedError as error:
            self.skipTest(f"待完成 {error}")


if __name__ == "__main__":
    unittest.main()
