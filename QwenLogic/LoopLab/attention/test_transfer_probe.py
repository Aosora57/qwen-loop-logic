"""CPU-only tests for exact trajectory replay and paired S3 diagnostics."""
from argparse import Namespace
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import transfer_probe as tp
from attention.test_decision import model, dataset


class ProbeTest(unittest.TestCase):
    def test_replay_and_reject(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        net = tp.dt.Decision(model(), "E0")
        ds = dataset()
        z = np.stack([tp.dt.predict(net, ds, k)[0].numpy() for k in (2, 4)], axis=1)
        res = tp.trace(net, ds[0][::-1], z)
        np.testing.assert_array_equal(res["logits"][:, :, 1], z)
        self.assertEqual(res["nmse"].shape, (4, 2))
        self.assertTrue((res["kl_4_to_2"] >= -1e-12).all())
        for j, k in enumerate((2, 4)):
            bad = z.copy()
            bad[0, j, 0] += 1e-5
            with self.assertRaisesRegex(ValueError, f"K{k} replay"):
                tp.trace(net, ds[0], bad)
        with self.assertRaisesRegex(ValueError, "repeated"):
            tp.trace(net, [ds[0][0]]*2, z)

    def test_distances_and_group_bootstrap(self):
        h = torch.tensor([[[[2., 0.], [1., 0.]], [[1., 0.], [0., 1.]]]], dtype=torch.double)
        logits = torch.tensor([[[[0., 0.], [0., 0.]], [[0., 0.], [1., 0.]]]], dtype=torch.double)
        d = tp.distances(h, logits)
        np.testing.assert_allclose(d["cosine_distance"], [[0, 1]])
        np.testing.assert_allclose(d["nmse"], [[1, 2]])
        self.assertAlmostEqual(d["kl_2_to_4"][0, 1], np.log((1+np.e)/2)-.5)
        self.assertNotEqual(d["kl_4_to_2"][0, 1], d["kl_2_to_4"][0, 1])
        # Opposite effects within one stem must never be resampled separately.
        ci = tp.bootstrap(dict(x=np.array([-1., 1., 0.])), np.array([4, 4, 9]))
        self.assertEqual(ci["x"], dict(delta=0., ci95=[0., 0.]))

    def test_alignment_without_accuracy_gain(self):
        gold = np.zeros(4, dtype=int)
        data = {}
        for i, arm in enumerate(tp.ARMS):
            z = np.zeros((4, 2, 2, 4))
            z[:, :, 1, 1] = [[0, 0], [1, 0], [0, 1], [1, 1]]
            data[arm] = dict(logits=z, **{k: np.full((4, 2), 1.-i) for k in tp.METRICS})
        stats, paired = tp.analyze(data, gold, np.arange(4))
        for g in tp.GROUPS:
            self.assertEqual(stats["S3J"][g]["n"], 1)
        self.assertEqual(paired["cosine_distance_mean"]["ci95"], [-1., -1.])
        self.assertEqual(paired["k4_pct"]["ci95"], [0., 0.])
        report = tp.render(dict(source_run="test", seed=42, n=4, stems=4, statistics=stats, paired=paired))
        self.assertIn("余弦距离改善", report)
        self.assertIn("K4 准确率区间含零", report)

    def test_source_hash_chain(self):
        rows = [dict(example_id="x", answer=0)]
        env = dict(visible_devices_env="mock")
        info = dict(source_sha256={}, model_sha256={}, precision={}, environment=env)
        common = dict(run_id="source", arm="S3C", seed=42, deterministic=True, head="letter",
                      params=596049920, new_params=0)
        hp = dict(aux_weight=.1, microbatch_token_budget=1800, budget_sampling="independent K2,K4; mean loss")
        with tempfile.TemporaryDirectory() as tmp, patch.object(tp.dt.tr, "ATT_DIR", Path(tmp)), \
                patch.object(tp.dt, "_check_provenance"), patch.object(tp.report, "_environment", side_effect=dict):
            path = tp.dt.tr.run_dir("source", "S3C", 42)
            path.mkdir(parents=True)
            tp.write(path/"config.json", dict(common, **tp.SPEC, arm_spec=tp.SPEC, hyperparameters=hp,
                                             smoke=False, short=False, gate_path="P0", mode="causal"))
            (path/"best.pt").write_bytes(b"mock checkpoint")
            hashes = dict(config_sha256=tp.digest(path/"config.json"), checkpoint_sha256=tp.digest(path/"best.pt"))
            hist = [dict(aux=dict(active_fraction=1), dev=dict(correct=1, nll=.5))]*3
            tp.write(path/"train.json", dict(**common, **hashes, chosen=1, history=hist, smoke=False,
                                            short=False, gate_path="P0", updates=801, selection_k=4))
            np.savez(path/"dev.npz", ids=["x"], gold=[0], logits=np.zeros((1, 4, 4), dtype=np.float32))
            ks = [1, 2, 3, 4]
            tp.write(path/"eval_dev.json", dict(**common, **hashes, **info, split="dev", n=1, budgets=ks,
                     validation=dict(ids_match=True, gold_match=True, finite=True, budget_order=ks),
                     eval_index_sha256=tp.digest(tp.report.INDEX), train_sha256=tp.digest(path/"train.json"),
                     dev_sha256=tp.digest(path/"dev.npz")))
            self.assertEqual(tp.source("source", 42, "S3C", rows, info)[1].shape, (1, 2, 4))
            (path/"best.pt").write_bytes(b"other checkpoint")
            with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
                tp.source("source", 42, "S3C", rows, info)

    def test_path_safety(self):
        args = Namespace(run_id="probe", source_run="source", seed=42)
        with tempfile.TemporaryDirectory() as tmp, patch.object(tp.dt.tr, "ATT_DIR", Path(tmp)):
            out = tp.destination(args)
            self.assertEqual(out, Path(tmp)/"probe"/"S3J-S3C"/"s42")
            out.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                tp.destination(args)
            for args.run_id in ("source", "../x"):
                with self.assertRaises(ValueError):
                    tp.destination(args)


if __name__ == "__main__":
    unittest.main()
