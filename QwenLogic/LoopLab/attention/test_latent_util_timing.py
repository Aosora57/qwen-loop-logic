"""Synthetic tied-model replay, CPU only."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import latent_util_timing as t
from attention.test_decision import model
from attention.test_latent_tokens import mixed


class Timing(unittest.TestCase):
    def test_orders_and_ratios(self):
        for n in (4,6):
            schedule = t.orders(t.audit.ARMS[:n])
            for arm in schedule[0]:
                self.assertEqual(len({row.index(arm) for row in schedule}),4)
            samples = [dict(repeat=i,slot=j,arm=a,seconds=i*(2 if a=="V41A" else 1),
                            exact_logits=True,peak_gib=3,ms_per_sample=1)
                       for i,row in enumerate(schedule,1) for j,a in enumerate(row,1)]
            _,pairs = t.summarize(samples,schedule)
            self.assertEqual(pairs["V41A/V41T"]["ratios"],[2.]*4)
            with self.assertRaises(ValueError):
                t.summarize(samples[1:],schedule)
        with self.assertRaises(ValueError):
            t.orders(["V41A","V41A"])

    def test_all_reloads(self):
        torch.set_num_threads(1)
        x,pos = mixed()
        ds = ([(x,pos,torch.arange(2))],torch.tensor([0,1]),37)
        schedule = t.orders(t.audit.ARMS)
        lm = model().bfloat16()
        paths,expected = {},{}
        with TemporaryDirectory() as d,torch.no_grad(),redirect_stdout(io.StringIO()):
            for a in schedule[0]:
                lm.lm_head.weight[32].add_(.05)
                if a=="T1C":
                    net = t.timing.ShortJoint(lm,a)
                elif a=="V3D":
                    net = t.timing.LatentModel(lm,a,42)
                else:
                    net = t.dispatch.train.UtilModel(lm,a,42)
                paths[a] = Path(d)/(a+".pt")
                t.dt.tr.save_state(net,paths[a])
                expected[a] = net.eval()(x,pos,3).numpy()
            data = t.benchmark(lm,ds,schedule,paths,expected)
            results,pairs = t.summarize(data,schedule)
            self.assertEqual(len(data),32)
            self.assertTrue(all(s["exact_logits"] for s in data))
            self.assertIn("V42B/V42U",t.render(dict(orders=schedule,results=results,pairs=pairs,
                                                    card=dict(physical_index=4,uuid="tiny"))))
            expected["T1C"] += 1
            with self.assertRaisesRegex(ValueError,"warmup"):
                t.benchmark(lm,ds,schedule,paths,expected)


if __name__=="__main__":
    unittest.main()
