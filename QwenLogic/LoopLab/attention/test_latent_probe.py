"""Synthetic CPU checks for the frozen ridge analysis."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_probe as lp
import verify_decision


def fixture(arm,split):
    n = 64 if split=="train" else 20
    stages = ["step1","post"] if arm=="B" else ["step1","step2","step3","post"]
    g = torch.Generator().manual_seed(n)
    y = torch.arange(n)%4
    ids = [str(i) for i in range(n)]
    if split=="train":
        ids[0] = ids[5] = "13276"
    z = torch.randn((n,len(stages)-1,4),generator=g)
    result = dict(ids=ids,gold=y,stem_group=torch.arange(n)//2,stages=stages,all_logits=z,
                  logits=z[:,-1],last_logits=torch.randn((n,4),generator=g))
    for stage in stages:
        x = torch.randn((n,7 if arm=="C" else 15,6),generator=g)
        x[:,6] = x[:,4]
        if arm!="C":
            x[:,7:,:4] = torch.eye(4)[y][:,None]
        result[stage] = x.bfloat16()
    return result


class Probe(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_group_split_negative_and_ids(self):
        rows = lp.axis(fixture("D","train"))
        self.assertEqual(rows["ids"][0],rows["ids"][5])
        self.assertEqual(len(rows["row"]),64)
        g = rows["stem_group"]
        val,perm = lp.partition(g)
        self.assertEqual(len(set(g[val])),6)
        self.assertFalse(set(g[val])&set(g[~val]))
        self.assertTrue(np.array_equal(val,val[perm]))
        np.testing.assert_array_equal(np.sort(perm),rows["row"])
        np.testing.assert_array_equal(perm,lp.partition(g)[1])

    def test_analytic_ridge(self):
        g = torch.Generator().manual_seed(9)
        x = torch.randn((100,6),generator=g,dtype=torch.float64)
        x[:,1] = 3
        x[:,3] = x[:,4]
        x[:,5] *= 20
        y = torch.randn((100,4),generator=g,dtype=torch.float64)
        h = lp.merge(lp.moments(x[:80],y[:80]),lp.moments(x[80:],y[80:]))
        w,b = lp.ridge(h,.1)
        scale = x.std(0,correction=0)
        scale[scale==0] = 1.
        z = (x-x.mean(0))/scale
        expected = torch.linalg.solve(z.T@z+10*torch.eye(6),z.T@(y-y.mean(0)))
        torch.testing.assert_close(x@w+b,z@expected+y.mean(0))
        choice = lp.choose([{"lambda":v,"correct":a,"sse_per_item":e} for v,a,e in
                            [(1,4,.8),(.1,4,.8),(10,4,.9),(100,3,.1)]])
        self.assertEqual(choice["lambda"],1)

    def test_features_and_blind_selection(self):
        d = fixture("D","train")
        p = lp.projection(6)
        features = dict(lp.features(d["post"],p))
        self.assertEqual(len(features),21)
        self.assertEqual(features["concat"].shape,(64,6))
        self.assertEqual(features[lp.JOINT].shape,(64,12))
        self.assertTrue(torch.equal(features["optionD"],features["text_last"]))
        torch.testing.assert_close(features["options"],d["post"][:,1:5].float().mean(1))
        with redirect_stdout(io.StringIO()):
            split,models,selection = lp.fit_all(d,p)
        self.assertEqual(len(selection),2*4*21)
        dev = fixture("D","dev")
        pred = lp.predict_all(dev,p,models)
        self.assertTrue(np.array_equal(pred["post/latent"].argmax(1),dev["gold"].numpy()))
        dev["gold"] = (dev["gold"]+1)%4
        other = lp.predict_all(dev,p,models)
        for name in pred:
            np.testing.assert_array_equal(pred[name],other[name])

    def test_paired_intervals(self):
        g = np.array([0,0,1,2,3,4,5,5])
        d = np.array([1,0,-1,-1,1,0,0,1])
        a,b = lp.intervals([d,-d],g)
        self.assertEqual(a,verify_decision.intervals(d[None,:],g)[0])
        self.assertEqual(b,[-a[1],-a[0]])

    def test_all_arms(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(lp,"ROOT",Path(tmp)),redirect_stdout(io.StringIO()):
            for a in lp.ARMS:
                out = lp.output("run",a)
                out.parent.mkdir(parents=True)
                lp.rank.write(out.parent/"summary.json",dict(source={"arm":a},files={},script_sha256="model"))
                seen = []
                def load(run,arm,split):
                    seen.append(split)
                    return fixture(arm,split)
                s,artifacts = lp.analyze("run",a,out.parent,load)
                self.assertEqual(seen,["train","dev"])
                self.assertEqual(len(s["primary"]),2 if a=="D" else 0)
                path = lp.publish(out,s,lp.render(s),artifacts)
                self.assertTrue(path.is_file())
                with self.assertRaises(FileExistsError):
                    lp.output("run",a)
            report = lp.build("run","ALL",1)
            self.assertIn("D/post/latent − D2/post/latent",report.read_text())
            (out/"predictions.npz").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError,"digest"):
                lp.aggregate("run",Path(tmp)/"other")
            with self.assertRaises(ValueError):
                lp.output("..","D")


if __name__=="__main__":
    unittest.main()
