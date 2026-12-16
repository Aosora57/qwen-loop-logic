"""CPU-only content mapping and sensitivity checks."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import permutation as perm


class PermutationTest(unittest.TestCase):
    def test_content_equivariance(self):
        gold = np.array([3, 1])
        scores = np.eye(4)[gold][:, perm.ORDERS]
        m, a = perm.analyze(scores, gold, np.ones(2, bool))
        np.testing.assert_array_equal(a["predicted_content"], np.tile(gold[:, None], (1, 4)))
        self.assertEqual(m["pairwise_flip_pct"], 0)
        self.assertEqual(m["all_correct_pct"], 100)
        self.assertEqual(m["position_pct"], [25] * 4)

    def test_constant_slot_and_exclusion(self):
        scores = np.zeros((2, 4, 4))
        scores[1, :, 1] = 2
        m, _ = perm.analyze(scores, np.array([0, 0]), np.array([True, False]))
        self.assertEqual(m["pairwise_flip_pct"], 100)
        self.assertEqual(m["any_flip_pct"], 100)
        self.assertEqual(m["mean_accuracy_pct"], 25)
        self.assertEqual(m["all_correct_pct"], 0)
        self.assertEqual(m["position_pct"], [100, 0, 0, 0])
        self.assertEqual(m["tied_max_count"], 4)

    def test_worst_order_not_all_correct(self):
        answers = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
        scores = np.eye(4)[answers]
        m, _ = perm.analyze(np.take_along_axis(scores, perm.ORDERS[None], axis=2),
                             np.array([0, 0]), np.ones(2, bool))
        self.assertEqual(m["worst_order_accuracy_pct"], 50)
        self.assertEqual(m["all_correct_pct"], 0)
        self.assertEqual(m["pairwise_flip_pct"], 50)

    def test_risk(self):
        row = dict(text="A、B 两人", question="谁", answer=1, options=["A. A", "B. B", "C. C", "D. D"])
        self.assertFalse(perm.risks(row))
        for last in ("以上各项均正确", "A项正确", "A", "", "Ｄ.丁"):
            self.assertTrue(perm.risks(dict(row, options=["A", "B", "C", last])))

    def test_neutral_rotations_preserve_branch_tokens(self):
        import torch
        import tree

        class Template:
            def apply_chat_template(self, *args, **kwargs):
                return "prefix[REPLACE]suffix"

            def __call__(self, pieces, **kwargs):
                return {"input_ids": [list(map(ord, piece)) for piece in pieces]}

        rows = [dict(text="题", question="?", options=options) for options in
                (["A,甲", "Ｂ.长选项", "C·丙", "(D)丁"],
                 ["A同学", "B. A.保留", "Ｃ、", "D.末尾"])]
        tok = Template()
        encoded = tree.prepare(rows, tok, "R2C")
        length = max(len(x) for x, _ in encoded) + 3
        tokens = torch.tensor([x + [0] * (length-len(x)) for x, _ in encoded])
        pos = torch.tensor([p for _, p in encoded])
        items = [(tokens, pos, torch.arange(len(rows)))]
        for order in perm.ORDERS:
            batch, = perm.rotate_neutral(items, order)
            for i, (ids, ends) in enumerate(tree.prepare(rows, tok, "R2C", order)):
                self.assertEqual(batch[0][i].tolist(), ids + [0] * (length-len(ids)))
                self.assertEqual(batch[1][i].tolist(), ends)

    def test_prompt_matches_native_reordering(self):
        import common
        from extract import prompt

        class Template:
            def apply_chat_template(self, *args, **kwargs):
                return "prefix[REPLACE]suffix"

        rows = perm.dev_rows()
        for order in perm.ORDERS:
            for row in rows:
                rotated = perm.rotated(row, order)
                self.assertEqual(order[rotated["answer"]], row["answer"])
                self.assertEqual(prompt(rotated, Template(), range(4)), prompt(row, Template(), order))


if __name__ == "__main__":
    unittest.main()
