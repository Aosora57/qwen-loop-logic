"""CPU checks for frozen precision diagnostics, with tiny BF16 Qwen3."""
import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe_precision as probe
from test_attention import sample_batch, tiny_lm


class PrecisionTest(unittest.TestCase):
    def test_same_input_increment(self):
        module = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        module.weight.data.copy_(torch.eye(4))
        x = torch.ones((1, 3, 4), dtype=torch.bfloat16)
        x[:, 2] = 300
        result = probe.layer_stats(x, x, module, torch.tensor([1.125, 1.0]),
                                   torch.tensor([[True, True, False]]))
        for path in ("P3", "P3BF"):
            self.assertEqual(result[path]["projection"]["tokens"], 2)
            self.assertEqual(result[path]["projection"]["changed"], 4)
            self.assertEqual(float(result[path]["projection"]["norm2"]), 8)
            for key in ("increment_vs_p2", "branch_vs_fp32_p2"):
                value = probe.summarize(result[path][key])
                self.assertAlmostEqual(float(value["cosine"]), 1)
                self.assertEqual(value["relative_l2_error"], 0)

    @patch("torch.cuda.synchronize")
    @patch("torch.cuda.reset_peak_memory_stats")
    @patch("torch.cuda.max_memory_allocated", return_value=0)
    def test_frozen_loop(self, *_):
        torch.set_num_threads(1)
        device = torch.device("cpu")
        x, ends = sample_batch()
        ends[0] -= 2
        batches = ([(x, ends, torch.arange(2))], torch.tensor([0, 1]), 10)
        for arm in ("E6", "E7"):
            lm = tiny_lm().bfloat16()
            net = probe.intervene.Probe(lm, arm)
            net.gate_logits.data.uniform_(-0.0006, 0.0006)
            cfg = dict(params=sum(p.numel() for p in net.parameters() if p.requires_grad),
                       new_param_names=probe.train._new_param_names(net))
            state = net.state_dict()
            net.eval().requires_grad_(False)
            baseline = net(x, ends, 3).numpy()
            net.remove_gate_hooks()
            result = probe.replay(lm, arm, state, cfg, batches, device, None, None)
            json.dumps(result, allow_nan=False)
            self.assertEqual(len(result["layers"]), 30)
            for row in result["layers"]:
                self.assertEqual(row["paths"]["P0"]["projection"]["tokens"], 10)
                self.assertEqual(row["paths"]["P1"]["scaled_input"]["element_fraction"], 0)
            dev = probe.replay(lm, arm, state, cfg, batches, device, np.arange(2), baseline)
            self.assertEqual(set(dev["results"]), set(probe.model.GATE_PATHS))
            self.assertIsNone(dev["layers"])
            self.assertEqual(dev["results"]["P0"]["learned_vs_one"]["max_abs_logit_change"], 0)
            with self.assertRaisesRegex(ValueError, "archived"):
                probe.replay(lm, arm, state, cfg, batches, device, np.arange(2), baseline + 1)


if __name__ == "__main__":
    unittest.main()
