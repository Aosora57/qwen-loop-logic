"""U1 schedules, microbatch equivalence, costs and strict CPU reload with synthetic rows."""
from argparse import Namespace
from contextlib import redirect_stdout
import io
from pathlib import Path
import random
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from attention import compute_train as c
from attention.test_decision import model, dataset, CPU

dt = c.dt


class ComputeTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_plans(self):
        expected = dict(U1B=[610,1221,1831], U1Cx=[475,949,1424], U1Dx=[534,1068,1602])
        for arm, total in c.TOTAL.items():
            self.assertEqual(c.cuts(total), expected.get(arm,[267,534,801]))
            plan = list(c.schedule(arm,42,267,total))
            rng, k_rng = random.Random(42), random.Random(2068)
            order = [b for _ in range(7) for b, _ in dt.tr._epoch_batches(267,rng,k_rng)]
            self.assertEqual([b for b,k in plan], order[:total])
            if arm in c.BALANCED:
                for i in range(1,total,2):
                    self.assertEqual(sorted(plan[i-1][1]+plan[i][1]), [1,3])
            else:
                self.assertTrue(all(ks == c.ARMS[arm]["joint_budgets"] for b,ks in plan))
        self.assertEqual(list(c.schedule("U1D",42,267,801)), list(c.schedule("U1Dx",42,267,801)))
        self.assertNotEqual(list(c.schedule("U1D",42,267,801)),list(c.schedule("U1D",43,267,801)))

    def test_microbatches_and_flops(self):
        batch = dataset()[0][0]
        shape = c.geometry(batch,.003)
        self.assertEqual((shape["padding_tokens"],shape["valid_tokens"],shape["padded_tokens"]), (1,13,14))
        self.assertEqual([p["valid_tokens"] for p in shape["microbatches"]], [7,6])
        costs = c.costs(shape,[1,2])
        self.assertEqual(costs["valid_layer_tokens"], 13*60)
        self.assertEqual(costs["layer_tokens"], 14*60)
        self.assertEqual(costs["forward_examples"], 4)
        self.assertEqual(costs["forward_flops"], 2*60*(14*1024*(4096+2048+9216) + 2*7*8*2048))

    def test_matches_t1c_optimizer(self):
        ds = dataset()
        a = c.joint.ShortJoint(model(), "T1C")
        b = c.joint.ShortJoint(model(), "T1C")
        sa, sb = dt.training_state(a,CPU), dt.training_state(b,CPU)
        sched_a, sched_b = [dt.tr._scheduler(s[-1],801) for s in (sa,sb)]
        for i in range(2):
            c.transfer.update(a,ds,i,.003,sa,sched_a)
            c.update(b,ds,i,[1,3],c.geometry(ds[0][i],.003),sb,sched_b)
            for p,q in zip(a.parameters(),b.parameters(),strict=True):
                torch.testing.assert_close(p,q,atol=0,rtol=0)

    def test_roundtrip(self):
        ds = dataset()
        rows = [dict(example_id=str(i),answer=i%2) for i in range(4)]
        def info(device,spec):
            env = {k:"cpu" for k in ("device","python","torch","transformers","numpy","torch_cuda","torch_hip")}
            return dict(precision={},environment=env,data_manifest={},source_sha256={},model_sha256={})
        self.enterContext(patch.dict(c.os.environ))
        self.addCleanup(torch.use_deterministic_algorithms,torch.are_deterministic_algorithms_enabled())
        self.enterContext(patch.object(dt,"provenance",side_effect=info))
        self.enterContext(patch.object(dt,"index_rows",return_value=rows))
        self.enterContext(patch.object(dt,"load_tokenizer_and_model",side_effect=lambda *_:(None,model())))
        self.enterContext(patch.object(dt.tr,"load_chinese_splits",return_value=(rows,rows,[])))
        self.enterContext(patch.object(dt,"make_batches",return_value=ds))
        self.enterContext(patch.object(c,"BATCHES",2))
        self.enterContext(patch.dict(c.TOTAL,dict.fromkeys(c.TOTAL,6)))
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            self.enterContext(patch.object(dt.tr,"ATT_DIR",Path(tmp)))
            for arm in ("U1B","U1C","U1D","U3S"):
                args = Namespace(run_id="u",seed=42,arm=arm,deterministic=True,
                                 micro_scale=1.,smoke=False,eval=False,cpu=True)
                t = c.run(args)
                path = Path(tmp)/"u"/arm/"s42"
                self.assertEqual(t["updates"],6)
                self.assertEqual([r["end_step"] for r in t["history"]],[2,4,6])
                self.assertEqual(t["n"],12)
                self.assertEqual(t["valid_tokens"],78)
                self.assertEqual(t["layer_tokens"],14*6*dict(U1B=28,U1C=36,U1D=32,U3S=60)[arm])
                self.assertEqual(t["grad_max"],max(s["grad_norm"] for s in t["steps"]))
                with np.load(path/"candidates.npz") as candidates:
                    self.assertEqual(candidates["logits"].shape,(4,3,4))
                args.eval = True
                ev = c.run(args)
                self.assertTrue(ev["exact_selected"] and ev["exact_k1"])
                with self.assertRaises(FileExistsError):
                    c.run(args)
                args.eval, args.smoke, args.run_id = False,True,"smoke"
                smoke = c.run(args)
                self.assertTrue(smoke["exact_k1"])
                self.assertEqual(smoke["updates"],2)
                args.eval,args.smoke = True,False
                with self.assertRaises(ValueError):
                    c.run(args)


if __name__ == "__main__":
    unittest.main()
