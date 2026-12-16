"""CPU-only tests for the four-way timing harness."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import latent_token_timing as t
from attention.test_decision import model
from attention.test_latent_tokens import mixed


class TimingTests(unittest.TestCase):
    def test_reloads_and_scores(self):
        torch.set_num_threads(1)
        x,p = mixed()
        ds = ([(x,p,torch.arange(2))],torch.tensor([1,2]),37)
        paths,expected = {},{}
        lm = model()
        with TemporaryDirectory() as d,torch.no_grad(),redirect_stdout(io.StringIO()):
            for i,a in enumerate(t.NAMES):
                lm.lm_head.weight[32].add_(0.05*i)
                net = {"A":lambda:t.dt.Decision(lm,"B0"),"C":lambda:t.ShortJoint(lm,"T1C"),
                       "B":lambda:t.LatentModel(lm,"V3B",42),"D":lambda:t.LatentModel(lm,"V3D",42)}[a]()
                paths[a] = Path(d)/f"{a}.pt"
                t.dt.tr.save_state(net,paths[a])
                expected[a] = {k:t.dt.predict(net,ds,k)[0].numpy() for k in net.spec["budgets"]}
            with self.assertRaisesRegex(ValueError,"archived logits"):
                t.measure(net,ds,1,expected["D"][1]+1)
            samples = t.benchmark(model(),ds,paths,expected)
        self.assertEqual([(r["arm"],r["k"]) for r in samples],
                         [(a,k) for order,ks in zip(t.ORDERS,t.BUDGETS) for a in order for k in ks if k in expected[a]])
        self.assertTrue(all(r["seconds"]>0 and r["exact_logits"] and r["peak_gib"]==0 for r in samples))
        results,pairs = t.summarize(samples)
        s = dict(run_id="test",source_run="fake",card=dict(physical_index=3,uuid="synthetic"),
                 environment=dict(gpu=dict(name="tiny")),start_utc="x",end_utc="y",pairs=pairs,results=results)
        self.assertIn("D/C@3",t.render(json.loads(json.dumps(s,allow_nan=False))))

    def test_order_and_ratios(self):
        self.assertTrue(all(set(col)==set("ABCD") for col in zip(*t.ORDERS)))
        self.assertEqual(len({pair for order in t.ORDERS for pair in zip(order,order[1:])}),12)
        samples = [dict(arm=a,k=k,repeat=i,seconds=i*{"A":1,"B":1.25,"C":2,"D":2+k*.2}[a],
                        peak_gib=1,ms_per_sample=2,exact_logits=True)
                   for i in range(1,5) for a in "ABCD" for k in range(1,2 if a in "AB" else 4)]
        _,pairs = t.summarize(samples)
        self.assertEqual(set(pairs),{"B/A@1","D/C@1","D/C@2","D/C@3"})
        for key,ratio in zip(pairs,(1.25,1.1,1.2,1.3)):
            np.testing.assert_allclose(pairs[key]["ratios"],[ratio]*4)
        for incomplete in (samples[:-1],samples[:-1]+samples[:1]):
            with self.assertRaises(ValueError):
                t.summarize(incomplete)
        with self.assertRaises(ValueError):
            t.run("source","source")


if __name__=="__main__":
    unittest.main()
