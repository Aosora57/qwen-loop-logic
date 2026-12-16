"""Synthetic CPU coverage for matched text probes."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import latent_text_probe as t
from attention.test_decision import model
from attention.test_latent_tokens import mixed


class TestTextProbe(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_capture(self):
        x,p = mixed()
        order = torch.tensor([1,0])
        ds = ([(x[order],p[order],order)],torch.tensor([1,2]),37)
        lm = model().bfloat16()
        for net in (t.features.LatentModel(lm,"V3C",42),t.train.UtilModel(lm,"V41T",42)):
            net.eval().requires_grad_(False)
            states = {}
            def observe(event,step,h):
                states[event] = h
            scores = net(x,p,3,observer=observe)
            data = t.capture(net,ds)
            self.assertTrue(torch.equal(scores,data["logits"]))
            for stage,event in zip(t.STAGES,("step","suffix")):
                h = states[event]
                self.assertTrue(torch.equal(data[stage][:,0],h[torch.arange(2),p[:,-1]].float()))
                expected = torch.stack([h[0,:8],h[1,3:11]]).float().mean(1)
                self.assertTrue(torch.equal(expected,data[stage][:,1]))

    def test_same_probe(self):
        g = torch.Generator().manual_seed(42)
        h = torch.randn((64,15,4),generator=g,dtype=torch.bfloat16)
        h[:,6] = h[:,4]
        common = dict(ids=[str(i//2) for i in range(64)],gold=torch.arange(64)%4,stem_group=torch.arange(64)//2)
        old = dict(common,stages=list(t.STAGES),step3=h,post=h)
        reduced = torch.stack((h[:,5].float(),h[:,7:].float().mean(1)),1)
        text = dict(common,step3=reduced,post=reduced)
        _,ref,records = t.probe.fit_all(old,t.probe.projection(4))
        models,chosen = t.fit(text)
        for k,(w,b) in models.items():
            original = k.replace("mean","latent")
            self.assertEqual(chosen[k],records[original])
            self.assertTrue(torch.equal(w,ref[original][0]) and torch.equal(b,ref[original][1]))
        self.assertEqual(len(t.score(text,models)),16)

    def test_did(self):
        y = np.arange(8)%4
        ix = np.arange(8)
        values = {f"{a}/{stage}/{k}":np.eye(4)[(y+(ix>=n))%4]
                  for a,n in (("C",3),("V41T",4),("D",1),("V41A",7)) for k in t.KEYS for stage in t.STAGES}
        with patch.object(t.probe,"DRAWS",250):
            s = t.contrasts(values,y,ix//2)
        self.assertEqual(s["did"]["post/mean"]["net"],5)
        self.assertEqual(s["did"]["post/mean"]["delta_pp"],62.5)
        self.assertIn("+62.5000",t.render(s))


if __name__=="__main__":
    unittest.main()
