"""Synthetic cross-checks of independent U1 schedule reconstruction."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import compute_train as train
from attention import compute_report as r


class ComputeAuditTest(unittest.TestCase):
    def setUp(self):
        self.grouped = [[20, 30, 40], [600, 700, 800], [1000]*4]
        self.batches = [(torch.zeros(len(x), x[-1]),torch.tensor(x)[:,None]-1, list(range(len(x))))
                        for x in self.grouped]

    def test_reconstruct_all_training_steps(self):
        for arm,n in train.TOTAL.items():
            with self.subTest(arm=arm):
                self.assertEqual(r.spec(arm), train.ARMS[arm])
                self.assertEqual(r.CUTS[n],train.cuts(n))
                expected = list(r.expected(arm,self.grouped))
                plan = train.schedule(arm,42,len(self.grouped),n)
                scheduler = train.dt.tr._scheduler(torch.optim.SGD([torch.nn.Parameter(torch.ones(1))],lr=1e-5),n)
                execution = []
                for i, ((b,ks), want) in enumerate(zip(plan,expected,strict=True)):
                    shape = train.geometry(self.batches[b],1.)
                    actual = dict(step=i+1,data_pass=i//len(self.grouped)+1,batch=b,budgets=ks,
                                  lr=scheduler.get_last_lr()[0],**shape,**train.costs(shape,ks))
                    self.assertEqual(actual,want)
                    scheduler.optimizer.step()
                    scheduler.step()
                    execution.append(dict(actual,loss=1.,grad_norm=2.))
                self.assertEqual(train.totals(execution),r.aggregate(execution))

    def test_selection_and_tamper(self):
        arm = "U1D"
        steps = [dict(row,loss=1.,grad_norm=.1) for row in r.expected(arm,self.grouped)]
        history = []
        for i in range(3):
            history.append(dict(epoch=i+1,start_step=267*i+1,end_step=267*(i+1),selected=i==0,
                                peak=1.,seconds=1.,dev=dict(nll=1.,correct=1),
                                **train.totals(steps[i*267:(i+1)*267])))
        t = dict(train.totals(steps),history=history,steps=steps,train_tokens=2492412,micro_scale=1.,
                 updates=801,selection_k=3,new_param_grads={},new_param_delta={},chosen=1,
                 chosen_step=267,total_seconds=3.,peak_gib=1.)
        r.audit_steps(arm,t,self.grouped)
        with self.assertRaisesRegex(ValueError,"chosen"):
            r.audit_steps(arm,dict(t,chosen=2),self.grouped)
        steps[400]["microbatches"][0]["valid_tokens"] -= 1
        with self.assertRaisesRegex(ValueError,"microbatches"):
            r.audit_steps(arm,t,self.grouped)

    def test_compare_and_costs(self):
        rec, data = {}, {}
        s = r.ranks.stack([r.ranks.rank_scores(np.eye(4),np.arange(4))])
        for a in r.STEPS:
            data[a] = {k:s for k in range(1,r.MAIN[a]+1)}
            cost = r.aggregate(list(r.expected(a,self.grouped)))
            rec[a] = dict(costs=cost,train_seconds=1.,train_peak_gib=1.,chosen=1,train_card=3,eval_card=4,
                          history=[dict(dev=dict(correct=4,nll=1.,brier=.5))]*3,
                          latency={str(k):dict(ms_per_sample=2.,peak_gib=1.) for k in data[a]})
        text = r.render("synthetic",data,rec,np.arange(4))
        self.assertIn("U1E@3 − U1B@1",text)
        self.assertIn("U3S@2 − U1E@2",text)
        self.assertEqual(rec["U1E"]["costs"]["n"],rec["U1D"]["costs"]["n"])
        self.assertEqual(rec["U1E"]["costs"]["forward_examples"],2*rec["U1D"]["costs"]["forward_examples"])


if __name__ == "__main__":
    unittest.main()
