import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from reward_qwen import advantages, mask_for, questions, score


class Reward(unittest.TestCase):
    def test_group_normalization(self):
        self.assertEqual(advantages(torch.ones(4)).tolist(), [0.] * 4)
        self.assertEqual(advantages(torch.tensor([1., 0., 0., 1.])).tolist(), [1., -1., -1., 1.])

    def test_eos(self):
        samples = torch.tensor([[10, 11, 1, 1], [1, 1, 1, 1], [2, 3, 4, 5]])
        self.assertEqual(mask_for(samples, 1).sum(1).tolist(), [3, 1, 4])

    def test_evaluation(self):
        train, test = questions(1337)
        self.assertEqual(len(set(train)), 100)
        self.assertEqual(len(set(test)), 40)
        self.assertTrue(set(train).isdisjoint(test))
        self.assertEqual(test, questions(3407)[1])

    def test_objectives(self):
        self.assertTrue(score(1, 2, "4", "format"))
        self.assertFalse(score(1, 2, "4", "exact"))
        self.assertTrue(score(1, 2, " 3 ", "exact"))
        for bad in ("03", "3.0", "1+2=3", "3 or 4"):
            self.assertFalse(score(1, 2, bad, "format"))


if __name__ == "__main__":
    unittest.main()
