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
        import random
        rng = random.Random(5)
        h = [1, 2, 3]
        self.assertCountEqual(impl.replay(h, 9, rng), h)
        self.assertEqual(impl.replay([], 2, rng), [])
        self.assertEqual(len(set(impl.replay(h, 2, rng))), 2)
        self.assertRaises(ValueError, impl.replay, h, -1, rng)
        self.assertEqual(h, [1, 2, 3])

    def test_reference(self):
        self.check_cases(core_reference)

    def test_student(self):
        try:
            self.check_cases(core)
        except NotImplementedError as error:
            self.skipTest(f"待完成 {error}")


if __name__ == "__main__":
    unittest.main()
