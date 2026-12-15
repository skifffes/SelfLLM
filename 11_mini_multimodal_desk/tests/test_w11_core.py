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
        self.assertEqual(impl.match([1, 0], [[9, 9], [1, 0]]), 1)
        self.assertEqual(impl.match([1, 0], [[1, 0], [2, 0]]), 0)
        self.assertRaises(ValueError, impl.match, [0, 0], [[1, 2]])
        self.assertRaises(ValueError, impl.match, [1, 2], [[1]])
        self.assertRaises(ValueError, impl.match, [1], [])

    def test_reference(self):
        self.check_cases(core_reference)

    def test_student(self):
        try:
            self.check_cases(core)
        except NotImplementedError as error:
            self.skipTest(f"待完成 {error}")


if __name__ == "__main__":
    unittest.main()
