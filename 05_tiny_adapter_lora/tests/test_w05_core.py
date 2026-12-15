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
        import torch
        w = torch.ones(2, 3)
        a = torch.tensor([[1., 2., 3.], [0., 1., 0.]])
        b = torch.eye(2)
        self.assertTrue(torch.equal(impl.adapt(w, a, b, 4), torch.tensor([[3., 5., 7.], [1., 3., 1.]])))
        self.assertTrue(torch.equal(impl.adapt(w, a, b * 0, 4), w))
        self.assertTrue(torch.equal(w, torch.ones_like(w)))

    def test_reference(self):
        self.check_cases(core_reference)

    def test_student(self):
        try:
            self.check_cases(core)
        except NotImplementedError as error:
            self.skipTest(f"待完成 {error}")


if __name__ == "__main__":
    unittest.main()
