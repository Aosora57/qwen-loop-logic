"""CPU checks using synthetic endpoint scores and metadata."""
from argparse import Namespace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preserve_report as p


class PreserveReportTest(unittest.TestCase):
    def setUp(self):
        self.y = np.zeros(8, dtype=int)
        self.groups = np.arange(8)//2
        self.values = {}
        for name, shift in (("B0", 2), ("low", 1), ("high", 0)):
            z = np.zeros((8, 4))
            z[:, 0] = np.where((np.arange(8) >> shift) & 1, 1., -1.)
            self.values[name] = p.rank.rank_scores(z, self.y)

    def test_pairs_and_events(self):
        pairs = list(p.contrasts(p.ARMS))
        self.assertEqual(len(set(pairs)), len(pairs))
        for expected in (("T2A@1", "B0"), ("T2B@2", "euler"), ("T3F@2", "first10"),
                         ("T3F@2", "T2B@2"), ("T2C@2", "T2A@1"), ("T2D@2", "T2D@1")):
            self.assertIn(expected, pairs)
        scores = {key: p.rank.stack([self.values[v]]) for key, v in
                  (("B0", "B0"), ("T2A@1", "low"), ("T2C@1", "low"), ("T2C@2", "high"))}
        self.assertEqual(list(p.events(scores, "T2C")["counts"].values()), [1]*8)
        self.assertEqual(p.events(scores, "T2A")["deep_minus_low"], 0)

    def test_recipe(self):
        self.assertEqual(p.spec("T3F")["window"]["alpha"], [1., .1])
        self.assertEqual(p.spec("T2B")["window"]["method"], "euler")
        self.assertEqual(p.spec("T2A")["budgets"], [1])
        for arm in p.ARMS:
            self.assertEqual(p.recipe(arm, {})["aux_weight"], .1 if arm in ("T2C", "T2D") else 0.)

    def test_endpoint_and_invalid_costs(self):
        scores = {1: self.values["low"], 2: self.values["high"]}
        d = {str(k): dict(correct=4, n=8, pct=50., nll=s["nll"].mean(), brier=s["brier"].mean())
             for k, s in scores.items()}
        tokens = 60*p.PADDED
        sunk = dict(seconds=5., layer_tokens=1000)
        inc = dict(seconds=1., layer_tokens=tokens)
        total = dict(seconds=6., layer_tokens=tokens+1000)
        zero = dict(seconds=0., layer_tokens=0)
        cost = dict(b0=sunk, increment=inc, cache_abcd=zero, training_total=total, full_with_abcd=total)
        aux = dict(n=12126, active=0., kl=0., weighted_aux_loss=0., base_loss=1.)
        row = dict(epoch=1, selected=True, peak=2., seconds=1., layer_tokens=tokens,
                   budget_hist=[0,267,267,0,0], dev=d["2"], dev_by_budget=d, aux=aux, loss=1.)
        t = dict(updates=267, train_tokens=2492412, layer_tokens=tokens, selection_k=2, chosen=1,
                 micro_scale=1., new_param_delta={}, new_param_grads={}, device="cuda", total_seconds=1.,
                 peak_gib=2., history=[row], cost=cost)
        p.check_epoch("T2B", t, scores, None, sunk)
        for bad in (dict(t, cost=dict(cost, full_with_abcd=inc)), dict(t, updates=266), dict(t, chosen=2),
                    dict(t, history=[dict(row, aux=dict(aux, active=.2))])):
            with self.assertRaises(ValueError):
                p.check_epoch("T2B", bad, scores, None, sunk)
        timing = dict(ms_per_sample=2., peak_gib=1.)
        resource = dict(eval_card=4, train_card=3, timing={"1":timing, "2":timing}, cost=cost, peak=2., active=0.)
        cell = ({"B0": self.values["B0"], "T2B@1": scores[1], "T2B@2": scores[2], "euler": scores[2]},
                dict(T2B=resource, B0=dict(eval_gpu=p.replay.GPU2, latency={"1":timing}, train_seconds=5., train_peak_gib=2.,
                      layer_tokens=1000), frozen={"euler": dict(timing, eval_card=3, layer_tokens=100)}))
        args = Namespace(arms=["T2B"], seeds=[42], source_run="src", run_id="test", replay_run="rerun42")
        text = p.render(args, [cell], self.groups)
        self.assertIn("T2B@2 − euler", text)
        self.assertIn("rerun42", text)
        self.assertIn("训练卡 3，评测卡 4", text)
        self.assertIn("euler（评测卡 3）", text)
        self.assertIn("B0 评测来自物理卡 2", text)

    def test_historical_training_independent_of_evaluation(self):
        def record(number):
            return dict(environment=dict(visible_devices_env=next(u for u,c in p.replay.CARDS.items() if c==number)))
        self.assertEqual(p.replay.training_cards("t201",record(3),record(2))["eval_card"],2)
        for run,train,evaluation in (("t201",3,4),("new",2,3),("new",4,2)):
            with self.assertRaisesRegex(ValueError,"GPU"):
                p.replay.training_cards(run,record(train),record(evaluation))

    def test_replay_run(self):
        args = Namespace(arms=["T2A"], seeds=[42], source_run="src", run_id="test",
                         cache_run="cache", replay_run="rerun42")
        with patch.object(p.replay, "audit", return_value=({}, {})) as audit, \
                patch.object(p, "read", side_effect=FileNotFoundError) as read:
            with self.assertRaises(FileNotFoundError):
                p.build(args)
            self.assertEqual(audit.call_args.args[0], "rerun42")
            read.assert_called_once_with(p.ROOT/"rerun42"/"B0"/"s42"/"summary.json")
            args.replay_run = "../invalid"
            with self.assertRaises(ValueError):
                p.build(args)
        with patch.object(sys, "argv", ["preserve_report.py"]), \
                patch.object(p, "build", return_value="") as build, patch("builtins.print"):
            p.main()
            self.assertEqual(build.call_args.args[0].replay_run, "t3replay01")

    def test_teacher_direction(self):
        z = np.array([[10.,0.,0.,0.], [0.,10.,0.,0.]])
        m = p.teacher_metrics(z, self.y[:2])
        self.assertEqual(m["trigger_fraction"], .5)
        self.assertEqual(m["wrong_over99"], 1)


if __name__ == "__main__":
    unittest.main()
