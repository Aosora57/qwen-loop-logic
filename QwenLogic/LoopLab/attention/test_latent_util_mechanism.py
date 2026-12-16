"""V4-1A mechanism tests. Tiny synthetic GQA instances only."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_util_mechanism as m
from attention.test_decision import model
from attention.test_latent_tokens import mixed


def net(arm):
    base = model().bfloat16()
    wrapper = m.train.UtilModel if arm=="V41A" else m.diag.lm.LatentModel
    return wrapper(base,arm,42).eval().requires_grad_(False)


def synthetic(n):
    x,pos = mixed()
    x,pos = x.repeat(n//2,1),pos.repeat(n//2,1)
    x[:,0] = torch.arange(n)%45+1
    y = torch.arange(n)%4
    rows = [dict(example_id=i,text=str(i),answer=int(y[i]),stem_group=i) for i in range(n)]
    ends = pos[:,1:6].clone()
    ends[:,-1] = m.features.starts(pos)-1
    return rows,([(x,pos,torch.arange(n))],y,int((pos[:,-1]+1).sum())),ends


class MechanismTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads,torch.get_num_threads())
        torch.set_num_threads(1)

    def test_rank(self):
        h = np.stack([np.eye(8),np.ones((8,8)),np.zeros((8,8))])
        value,fraction = m.effective_rank(h)
        np.testing.assert_allclose(value,[8,1,0],atol=1e-6)
        np.testing.assert_allclose(fraction,[1,.125,0],atol=1e-6)

    def test_frozen_gradients(self):
        _,ds,_ = synthetic(2)
        batch = ds[0][0]
        x,pos,ix = batch
        for arm in m.ARMS:
            model = net(arm)
            before = [p.clone() for p in model.parameters()]
            c,parts = m.gradient_batch(model,batch,ds[1],3)
            self.assertEqual(c,dict(text=19,text8=16,latent=16,suffix=18,answer=2))
            self.assertEqual(arm=="V41A","K3_aux" in parts)
            self.assertEqual(set(m.gradient_batch(model,batch,ds[1],1)[1]),{"K1_main"})
            main = parts["K3_main"]["energy"]
            self.assertEqual(main["post"]["latent"],0.)
            self.assertGreater(main["step3"]["latent"],0.)
            self.assertGreater(main["step3"]["text8"],0.)
            self.assertGreater(main["embed"]["latent"],0.)
            self.assertTrue(all(torch.equal(a,b) and b.grad is None for a,b in zip(before,model.parameters())))
            if arm=="V41A":
                aux = parts["K3_aux"]["energy"]
                self.assertNotIn("post",aux)
                self.assertGreater(aux["step3"]["latent"],0.)
                self.assertEqual(aux["step3"]["suffix"],0.)
                self.assertEqual(aux["step3"]["text"],0.)
                self.assertGreater(aux["step2"]["text8"],0.)
                self.assertEqual(aux["step1"]["answer"],0.)
                _,single = m.gradient_batch(model,(x[:1],pos[:1],ix[:1]),ds[1],3)
                _,other = m.gradient_batch(model,(x[1:],pos[1:],ix[1:]),ds[1],3)
                _,split = m.gradient_batch(model,batch,ds[1],3,limit=x.shape[1])
                for name in split:
                    def energy(data):
                        return data[name]["energy"]["step1"]["latent"]
                    self.assertAlmostEqual(energy(split),(energy(single)+energy(other))/4)
                stats = m.grad_stats([dict(losses=parts,counts=c)])
                peak = stats["K3_aux"]["step3"]["latent"]
                self.assertAlmostEqual(peak["weighted"],.1*peak["rms"])

    def test_old_and_new_native(self):
        _,ds,_ = synthetic(4)
        x,pos,_ = ds[0][0]
        for arm in m.ARMS:
            model = net(arm)
            expected = torch.stack([model(x,pos,k) for k in (1,2,3)],1)
            extra = None
            if arm=="V41A":
                extra = torch.stack([model(x,pos,k,return_aux=True)[1] for k in (1,2,3)],1)
            result = m.dev_forward(model,ds,expected,extra)
            self.assertEqual(result["rank"].shape,(4,6))
            self.assertTrue(np.all(result["rank_fraction"]<=1.))
            self.assertFalse(np.array_equal(result["causal"],result["all_out"]))
            np.testing.assert_array_equal(result["native"],expected[:,2].numpy())

    def test_probe_compatibility(self):
        model = net("V41A")
        cells = {}
        for split,n in (("dev",8),("train",20)):
            rows,ds,ends = synthetic(n)
            x,p,_ = ds[0][0]
            expected = None if split=="train" else torch.stack([model(x,p,k) for k in (1,2,3)],1)
            with patch.object(m.dt,"check_dev",return_value=rows):
                cells[split] = m.features.collect(model,"V41A",ds,rows,split,ends,expected)
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()):
            folder = Path(tmp)
            m.rank.write(folder/"summary.json",dict(source={},files={},script_sha256="test"))
            with patch.object(m.probe,"DRAWS",125):
                summary,files = m.probe.analyze("temporary","V41A",folder,lambda run,arm,split:cells[split])
                dev = files["predictions.npz"]
                z = dict(zip(dev["names"].tolist(),dev["scores"].transpose(1,0,2),strict=True))
                samples = {arm:dict(native=z["LM/K3"],causal=z["LM/K3"],all_out=z["LM/K2"],
                    ids=dev["ids"],gold=dev["gold"],groups=dev["stem_group"],
                    rank=np.ones((8,6)),rank_fraction=np.ones((8,6))/8) for arm in m.ARMS}
                result = m.contrasts(samples,dict.fromkeys(m.ARMS,z))
            self.assertIn("shuffle/post/answer+latent",summary["metrics"])
            self.assertEqual(len(summary["selection"]),168)
            self.assertEqual(result["interaction"]["step3/answer"]["ci95"],[0.,0.])
            self.assertEqual(result["interaction"]["block"]["net"],0)
            result["gradients"] = dict.fromkeys(m.ARMS,{})
            self.assertIn("post/answer+text",m.render(result))
            json.dumps(result,allow_nan=False)


if __name__=="__main__":
    unittest.main()
