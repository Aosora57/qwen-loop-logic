"""Synthetic checks for the paired V3 analyses."""
import unittest
import numpy as np

from attention import latent_token_report as r


class ReportTest(unittest.TestCase):
    def test_ledger(self):
        groups = [[11,12],[15]]
        for arm,ref in [("V3B","U1A"),("V3D","U1E")]:
            a = next(r.expected_steps(arm,groups,42))
            b = next(r.cost.expected(ref,groups,42))
            self.assertEqual([i["n"] for i in a["microbatches"]],[i["n"] for i in b["microbatches"]])
            self.assertEqual(a["padding_tokens"],b["padding_tokens"])
            self.assertEqual(a["layer_tokens"]-b["layer_tokens"],a["n"]*8*(28 if arm=="V3B" else 64))
            self.assertGreater(a["forward_flops"],b["forward_flops"])

    def test_complement(self):
        def score(mask):
            z = np.eye(4)[1-np.asarray(mask)]
            return r.ranks.stack([r.ranks.rank_scores(z,np.zeros(len(z),int))])
        data = {k:score(v) for k,v in {
            "A@1":[1,0,0,0], "B@1":[1,1,0,0], "C@1":[1,0,0,0], "C@2":[1,0,0,1], "C@3":[1,0,0,0],
            "D@1":[0,0,0,0],"D@2":[1,0,0,0],"D@3":[1,1,1,0]}.items()}
        s = r.compare(data,np.array([0,1,1,2]))
        self.assertEqual(s["interaction"]["3"]["net"],1)
        self.assertEqual(s["interaction"]["depth"]["net"],3)
        t = s["transfers"]["D"]
        self.assertEqual((t["escaped"],t["newly_all_wrong"],t["all_wrong"]),(2,1,1))
        self.assertEqual((t["counts"]["101"],t["counts"]["001"]),(1,2))

    def test_lr_probe(self):
        from attention.latent_lr_report import compare_steps
        first = dict(batch=3,budgets=[1,3],width=26,microbatches=[],lr=1e-6,loss=1.,
                     grad_norm=1.,token_grad=[.2]*8,token_grad_clipped=[.1]*8,token_update=[1.]*8)
        steps = [dict(first,step=i+1,token_lr=5e-6,token_update=[5.]*8) for i in range(801)]
        self.assertEqual(compare_steps(steps,first), [5.]*8)
        steps[-1]["token_lr"] = 1e-6
        with self.assertRaises(ValueError):
            compare_steps(steps,first)

    def test_paired_initialization(self):
        def record(name):
            return [{"init":{"sha256":name}}]
        r.init_checks({"A":[{}],"B":record("x"),"D":record("x"),"D2":record("x")})
        with self.assertRaises(ValueError):
            r.init_checks({"A":[{}],"D":record("x"),"D2":record("y")})
