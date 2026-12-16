"""CPU-only tree attention and shared-head checks."""
from contextlib import ExitStack
from itertools import permutations
from pathlib import Path
import sys
import unittest

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from attention import decision, tree
from test_attention import tiny_lm


def inputs(order=(0, 1, 2, 3)):
    options = [[14, 15], [16], [17, 18, 19], [20, 21]]
    x, ends = [10, 11, 12, 13], [1, 3]
    for i in order:
        x.extend(options[i])
        ends.append(len(x) - 1)
    x.extend([22, 23])
    return x, ends + [len(x) - 1]


class TreeTest(unittest.TestCase):
    def test_layout(self):
        positions = torch.tensor([[1, 3, 5, 6, 9, 11, 13], [2, 2, 3, 4, 5, 6, 7]])
        for mode in tree.MODES:
            mask, pos = tree.layout(positions, 16, mode)
            self.assertEqual(mask.dtype, torch.bool)
            self.assertEqual(mask.shape, (2, 1, 16, 16))
            self.assertTrue(mask.any(-1).all())
            for i, p in enumerate(positions.tolist()):
                for q in range(p[-1] + 1):
                    allowed = list(range(q + 1))
                    for j in range(2, 6):
                        if p[j-1] < q <= p[j]:
                            allowed = list(range(p[1] + 1)) + list(range(p[j-1] + 1, q + 1))
                    self.assertEqual(mask[i, 0, q].nonzero().flatten().tolist(), allowed)
                self.assertFalse(mask[i, :, :, p[-1]+1:].any())
            expected = list(range(14)) if mode == "R2A" else [0,1,2,3,4,5,4,4,5,6,4,5,12,13]
            self.assertEqual(pos[0, :14].tolist(), expected)

    @torch.no_grad()
    def test_isolation_suffix_access_and_padding(self):
        lm = tiny_lm()
        ids, p = inputs()
        x = torch.tensor([ids])
        pos = torch.tensor([p])
        for mode in tree.MODES:
            with self.subTest(mode=mode):
                reference = tree.forward_hidden(lm, x, pos, 3, mode)
                altered = x.clone()
                altered[:, p[1]+1:p[2]+1] = 40
                pair = torch.cat((x, altered))
                pair = torch.cat((pair, torch.tensor([[50, 52], [57, 59]])), dim=1)
                out = tree.forward_hidden(lm, pair, pos.expand(2, -1), 3, mode)
                torch.testing.assert_close(out[0, :len(ids)], reference[0], atol=1e-5, rtol=1e-5)
                for span in (slice(None, p[1]+1), slice(p[2]+1, p[5]+1)):
                    torch.testing.assert_close(out[0, span], out[1, span], atol=1e-5, rtol=1e-5)
                for index in (p[2], p[6]):
                    self.assertGreater(float((out[0,index] - out[1,index]).abs().max()), 1e-5)

    @torch.no_grad()
    def test_all_permutations_with_shared_heads(self):
        orders = list(permutations(range(4)))
        x, pos = map(torch.tensor, zip(*(inputs(order) for order in orders)))
        for arm, k in (("R2C", 1), ("R2CC", 1), ("R2D", 3), ("R2DC", 3)):
            with self.subTest(arm=arm):
                lm = tiny_lm()
                lm.lm_head.weight = lm.model.embed_tokens.weight
                net = decision.Decision(lm, arm).eval()
                z = net(x, pos, k)
                torch.testing.assert_close(z, z[0][torch.tensor(orders)], atol=1e-5, rtol=1e-5)

    def test_all_layers_masked_and_differentiable(self):
        lm = tiny_lm()
        lm.lm_head.weight = lm.model.embed_tokens.weight
        net = decision.Decision(lm, "R2D")
        ids, ends = inputs()
        calls = []
        with ExitStack() as hooks:
            def record(module, args, kwargs):
                calls.append((module, kwargs["attention_mask"]))
            for layer in lm.model.layers:
                hooks.callback(layer.register_forward_pre_hook(record, with_kwargs=True).remove)
            scores = net(torch.tensor([ids]), torch.tensor([ends]), 3)
            scores.square().sum().backward()
        self.assertEqual([m for m, _ in calls], [lm.model.layers[i] for i in
                         [*range(9), *(list(range(9, 19))*3), *range(19, 28)]])
        self.assertTrue(all(mask is calls[0][1] for _, mask in calls))
        for param in (lm.model.embed_tokens.weight, net.head.key.weight, net.head.query.weight,
                      *(layer.self_attn.o_proj.weight for layer in lm.model.layers)):
            self.assertTrue(torch.isfinite(param.grad).all() and param.grad.abs().max() > 0)

    def test_real_tokenizer_and_empty_option(self):
        from transformers import AutoTokenizer
        folder = LAB.parent / "model"
        if not (folder / "tokenizer.json").exists():
            self.skipTest("Local tokenizer not installed")
        tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        row = dict(text="条件", question="", options=["A. 一", "Ｂ．二", "C、", "D, 四"])
        for mode in ("R2A", "R2B"):
            self.assertEqual(tree.prepare([row], tok, mode), decision.extract.prepare([row], tok))
        for order in permutations(range(4)):
            (ids, p), = tree.prepare([row], tok, "R2C", order)
            self.assertEqual(len(p), 7)
            self.assertTrue(all(a < b for a, b in zip(p, p[1:])))
            content = ["一", "二", "", "四"]
            for j, i in enumerate(order):
                self.assertEqual(tok.decode(ids[p[j+1]+1:p[j+2]+1]), "\n选项：" + content[i])
            self.assertNotIn("大写字母", tok.decode(ids))


if __name__ == "__main__":
    unittest.main()
