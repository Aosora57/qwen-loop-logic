"""Synthetic CPU checkpoints and score archives for the T4 audit."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import residual_report as r


def metric(z, y):
    s = r.rank.rank_scores(z, y)
    hit = s["rank"] == 1
    return dict(n=len(y), correct=int(hit.sum()), pct=100*hit.mean(),
                nll=s["nll"].mean(), brier=s["brier"].mean())


class ResidualReportTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(r, "ROOT", self.root))
        self.rng = np.random.default_rng(47)
        self.y = np.zeros(4, np.int64)
        self.ids = np.array(list("abcd"))
        self.rows = [dict(example_id=i, answer=0) for i in self.ids]
        self.base = self.rng.normal(size=(4, 4)).astype(np.float32)
        self.base[:, 0] = [5, -5, 5, -5]
        self.src = self.root/"src"/"B0"/"s42"
        self.src.mkdir(parents=True)
        self.tensors = {"base.weight": torch.tensor([.5, .25], dtype=torch.bfloat16)}
        torch.save(self.tensors, self.src/"best.pt")
        self.lat = dict(batch_count=36, seconds=.004, peak_gib=1., ms_per_sample=1.)
        self.anchor = dict(eval_gpu=next(u for u,c in r.CARDS.items() if c==2), run_id="src", seed=42, chosen=3, train_seconds=3., train_peak_gib=2.,
                           layer_tokens=r.PADDED*84, sha256={"best.pt":r.digest(self.src/"best.pt")},
                           hyperparameters={}, source_sha256={}, latency={"1":self.lat})
        self.env = dict(device="cuda", cuda_available=True, gpu=dict(name="synthetic", count=1, total_memory_gib=32),
                        visible_devices_env=next(u for u,c in r.CARDS.items() if c==3), platform="linux", python="3", torch="2", transformers="4",
                        numpy="2", torch_cuda="mock", torch_hip=None, model_dir="synthetic")
        self.shared = dict(protocol=dict(environment=r.rank.report._environment(self.env), precision={}),
                           validation=dict(manifest={}, model={}))

    def make(self, arm):
        folder = self.root/"new"/arm/"s42"
        folder.mkdir(parents=True)
        a = torch.full((8,1024), .25)
        b = torch.full((1024,8), .125)
        torch.save(dict(self.tensors, A=a, B=b), folder/"best.pt")
        z = np.stack((self.base, self.base.copy()), axis=1)
        z[1, 1, 0] = 4
        if arm == "T4P":
            z[2, 1, 0] = -4
        np.savez(folder/"dev.npz", ids=self.ids, gold=self.y, logits=z)
        low, high = [metric(x, self.y) for x in z.transpose(1,0,2)]
        before = dict(k1_exact=True, k2_exact=True, valid_tokens=r.VALID, k1=low, k2=low,
                      first_rms=1., second_rms=.9, changed_element_fraction=0., relative_drift=0.,
                      logit_rms=0., logit_max_abs=0., changed_answers=0, effective_rms=0., delta_rms=0.)
        diff = z[:, 1]-self.base
        after = dict(before, k2=high, k2_exact=False, changed_element_fraction=.25, relative_drift=.1,
                     effective_rms=.5, delta_rms=.51, logit_rms=float(np.sqrt(np.mean(diff**2))),
                     logit_max_abs=float(np.abs(diff).max()), changed_answers=1 if arm == "T4C" else 2)
        sunk = dict(seconds=3., layer_tokens=r.PADDED*84)
        init = dict(run_id="src", seed=42, arm="B0", chosen=3, cost=sunk, sha256=self.anchor["sha256"])
        common = dict(run_id="new", seed=42, arm=arm, head="letter", deterministic=True, params=r.BASE+r.EXTRA,
                      new_params=r.EXTRA, initialization=init)
        train = dict(smoke=False, short=False, gate_path="P0", base_params=r.BASE, trainable_params=r.EXTRA)
        info = dict(environment=self.env, precision=dict(residual="float32", residual_add="float32"),
                    model_sha256={}, source_sha256=r.sources("residual_preserve.py","frozen_sweep.py"))
        spec = r.spec(arm)
        hp = dict(lr=1e-4, epochs=1, microbatch_token_budget=2350, budget_sampling="fixed K2",
                  selection="fixed_epoch_1", initialization="A kaiming_uniform sqrt(5), B zero", residual_scale=1.)
        cfg = dict({**common, **spec, **info, **train}, mode="causal", arm_spec=spec, tied_embeddings=True,
                   new_param_names=["A", "B"], trainable_tensors=2, frozen_backbone=True, hyperparameters=hp,
                   data=dict(train=12126, dev=4, test=1594, train_tokens=2492412, manifest={}))
        (folder/"config.json").write_text(json.dumps(cfg))
        identity = dict(common, config_sha256=r.digest(folder/"config.json"),
                        checkpoint_sha256=r.digest(folder/"best.pt"), device="cuda")
        row = dict(epoch=1, n=12126, seconds=1., peak=1., selected=True, layer_tokens=r.PADDED*32,
                   budget_hist=[0,0,267,0,0], dev=high, loss=1.)
        costs = dict(b0=sunk, increment=dict(seconds=1., layer_tokens=r.PADDED*32),
                     training_total=dict(seconds=4.,layer_tokens=r.PADDED*116))
        gradients = [dict(A=0., B=1., norm=1.)]+[dict(A=.5, B=.5, norm=1.)]*266
        t = dict(identity, **train, updates=267, selection_k=2, chosen=1, train_tokens=2492412,
                 layer_tokens=r.PADDED*32, eval_budgets=[1,2], frozen_equal=True, micro_scale=1.,
                 reload_max_diff=0., state_dict_keys_match=True, reloaded=after, before=before, after=after,
                 total_seconds=1., peak_gib=1., history=[row], gradients=gradients,
                 new_param_grads=dict(A=.5,B=1.), new_param_delta=dict(A=.1,B=.125),
                 ba_frobenius=256., cost=costs)
        (folder/"train.json").write_text(json.dumps(t))
        ev = dict(identity, **info, split="dev", n=4, train_sha256=r.digest(folder/"train.json"),
                  eval_index_sha256=r.digest(r.INDEX), dev_sha256=r.digest(folder/"dev.npz"), tree=None,
                  budgets=[1,2], frozen_equal=True, after=after, latency={"1":self.lat,"2":self.lat},
                  peak_gib=1., seconds_total=.008,
                  validation=dict(finite=True, ids_match=True, gold_match=True, budget_order=[1,2]))
        (folder/"eval_dev.json").write_text(json.dumps(ev))
        return z, t, folder

    def test_audit_and_report(self):
        data = {"B0":r.rank.rank_scores(self.base, self.y)}
        rec = {"B0":self.anchor}
        for arm in r.ARMS:
            self.make(arm)
            lo, hi, rec[arm] = r.load("new", arm, self.rows, self.anchor, self.base, self.shared)
            data[arm+"@1"], data[arm+"@2"] = lo, hi
        text = r.render("new", "src", [42], np.array([0,0,1,1]), [(data,rec)])
        self.assertIn("T4C@2 − T4P@2", text)
        self.assertIn("训练卡 3，评测卡 3", text)
        self.assertIn("跨卡延迟不作比较", text)
        self.assertIn("|T4C|1|1|0|0|0|0|0|2|+1|", text)
        self.assertIn("|T4P|1|1|0|0|0|0|1|1|+0|", text)

    def test_eval_card_guard(self):
        _,_,folder = self.make("T4P")
        path = folder/"eval_dev.json"
        ev = r.read(path)
        ev["environment"]["visible_devices_env"] = self.anchor["eval_gpu"]
        path.write_text(json.dumps(ev))
        with self.assertRaisesRegex(ValueError,"GPU"):
            r.load("new","T4P",self.rows,self.anchor,self.base,self.shared)

    def test_checkpoint_and_logits_tampering(self):
        z, t, folder = self.make("T4C")
        z[0,0,0] += .1
        with self.assertRaisesRegex(ValueError, "K1"):
            r.verify_probe(z, self.base, self.y, t["before"], t["after"])
        z[:,0] = self.base
        with self.assertRaisesRegex(ValueError, "RMS"):
            r.verify_probe(z, self.base, self.y, t["before"], dict(t["after"], logit_rms=0.))
        torch.save({"base.weight":torch.ones(2,dtype=torch.bfloat16)}, self.src/"best.pt")
        with self.assertRaisesRegex(ValueError, "Frozen tensor"):
            r.weights(folder/"best.pt", self.src/"best.pt", t)
        with self.assertRaisesRegex(ValueError, "training_total"):
            r.training(dict(t, cost=dict(t["cost"],training_total={})), t["cost"]["b0"])

    def test_cli_guards(self):
        for run, seeds in (("../out",[42]), ("new",[42,42]), ("src",[42])):
            with self.assertRaises(ValueError):
                r.build(run, "src", seeds)


if __name__ == "__main__":
    unittest.main()
