"""CPU-only V3 tests with random, tiny tied Qwen3 models."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import latent_token_model as m
from attention.test_decision import model
from attention.short_joint import ShortJoint
from common import loss


def mixed():
    x = torch.arange(1,41).view(2,20)
    pos = torch.tensor([[0,1,2,3,4,6,16],[0,1,2,3,5,10,19]])
    x[0,17:] = 0
    return x,pos


class LatentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x,self.pos = mixed()
        self.lm = model()

    def net(self,arm="V3D"):
        return m.LatentModel(self.lm,arm,42)

    def test_suffix_and_split_unicode(self):
        x,p = self.x.clone(),self.pos.clone()
        p[0,5] -= 1
        for row,start in zip(x,m.starts(p)):
            row[start:start+9] = torch.tensor(m.SUFFIX)
        ds = ([(x,p,torch.arange(2))],torch.tensor([1,2]),37)
        m.validate_batches(ds)
        x[0,8] += 1
        with self.assertRaisesRegex(ValueError,"suffix"):
            m.validate_batches(ds)

    def test_initialization_and_controls(self):
        rng = torch.random.get_rng_state()
        d = self.net()
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        self.assertTrue(torch.equal(d.reasoning_tokens,self.net("V3B").reasoning_tokens))
        self.assertTrue(torch.equal(d.reasoning_tokens,self.net("V3D2").reasoning_tokens))
        self.assertTrue(torch.equal(d.reasoning_tokens[:1],self.net("V3D4").reasoning_tokens))
        self.assertEqual(len(d.reasoning_tokens.unique(dim=0)),8)
        for arm,spec in m.ARMS.items():
            net = self.net(arm)
            self.assertEqual(net.reasoning_tokens.shape,(spec["token_rows"],32))
            self.assertEqual(net.reasoning_tokens.requires_grad,spec["token_trainable"])
            self.assertEqual(net.reasoning_tokens.dtype,torch.float32)
            self.assertIs(net.base.lm_head.weight,net.base.model.embed_tokens.weight)
            if net.n_tokens:
                self.assertNotEqual(net.reasoning_tokens.data_ptr(),net.initial_tokens.data_ptr())
        fixed = self.net("V3D1")
        expected = self.lm.lm_head.weight[13].detach().clone()
        with torch.no_grad():
            self.lm.lm_head.weight[13].fill_(0.)
        self.assertTrue(torch.equal(fixed.reasoning_tokens,expected.expand(8,-1)))

    @torch.no_grad()
    def test_zero_equivalence_and_mixed_padding(self):
        x,p = self.x,self.pos
        for arm,ref in (("V3A",m.Decision(self.lm,"B0")),("V3C",ShortJoint(self.lm,"T1C"))):
            net = self.net(arm)
            for k in net.spec["budgets"]:
                self.assertTrue(torch.equal(net(x,p,k),ref(x,p,k)))
        b,d = self.net("V3B"),self.net("V3D")
        self.assertTrue(torch.equal(b(x,p,1),d(x,p,1)))
        with self.assertRaises(ValueError):
            b(x,p,2)
        altered = x.clone()
        altered[0,17:] = 33
        for k in (1,2,3):
            z = d(x,p,k)
            self.assertTrue(torch.equal(z,d(altered,p,k)))
            torch.testing.assert_close(z[:1],d(x[:1,:17],p[:1],k),atol=1e-5,rtol=1e-5)
            mask = m.causal_mask(p,x.shape[1],8)
            torch.testing.assert_close(z,d(x,p,k,mask=mask),atol=1e-5,rtol=1e-5)

    @torch.no_grad()
    def test_splice_positions_visibility_and_persistence(self):
        x,p = self.x,self.pos
        net = self.net()
        inputs = self.lm.model.embed_tokens(x)
        z = net.embeddings(x,p)
        self.assertEqual(z.shape,(2,28,32))
        for j,start in enumerate(m.starts(p)):
            self.assertTrue(torch.equal(z[j],torch.cat([inputs[j,:start],net.reasoning_tokens,inputs[j,start:]])))
        mask = m.causal_mask(p,20,8)
        self.assertTrue(mask[0,0,8,:9].all())
        self.assertFalse(mask[0,0,7,8:].any())
        self.assertTrue(mask[0,0,24,8:16].all())
        self.assertFalse(mask[0,0,:,25:].any())
        starts,states = [],[]
        def hook(layer,args,kwargs):
            starts.append(args[0])
            self.assertTrue(torch.equal(kwargs["position_ids"],torch.arange(28)[None]))
        with self.lm.model.layers[6].register_forward_pre_hook(hook,with_kwargs=True):
            a = net(x,p,3,observer=lambda event,step,h: states.append(h))
        self.assertEqual(len(starts),3)
        for i,h in enumerate(starts):
            self.assertTrue(torch.equal(h,states[i+1]))
        other = []
        b = net(x,p,3,tokens=torch.zeros_like(net.reasoning_tokens),
                observer=lambda event,step,h: other.append(h))
        self.assertFalse(torch.equal(a,b))
        for i,count in enumerate(m.starts(p)):
            self.assertTrue(torch.equal(states[-1][i,:count],other[-1][i,:count]))
        self.assertFalse(torch.equal(states[1],states[2]))

    def test_preflight_synthetic(self):
        from attention import latent_preflight as pf
        check = pf.mixed_checks(self.lm,self.x,self.pos,42)
        self.assertTrue(check["continued_exact"])
        self.assertTrue(check["causal_text_exact"])
        step = pf.update_check(self.lm,self.x,self.pos,torch.tensor([0,2]),42)
        self.assertTrue(step["restored_exact"])
        self.assertGreater(step["logit_max_abs"],0)
        self.assertGreater(min(step["bf16_changed"]),0)

    def test_gradients_update_and_reload(self):
        x,p = self.x,self.pos
        for arm in ("V3B","V3D","V3D4"):
            net = self.net(arm)
            opt = torch.optim.AdamW([net.reasoning_tokens],lr=1e-5)
            before = net.initial_tokens.clone()
            with torch.autocast("cpu",dtype=torch.bfloat16):
                value = sum(loss(net(x,p,k),torch.tensor([1,3])).mean() for k in (1,net.spec["selection_budget"]))
            value.backward()
            self.assertTrue((net.reasoning_tokens.grad.norm(dim=1)>0).all())
            opt.step()
            self.assertTrue(torch.equal(net.initial_tokens,before))
            self.assertFalse(torch.equal(net.reasoning_tokens.bfloat16(),before.bfloat16()))
            fresh = m.LatentModel(model(),arm,17)
            fresh.load_state_dict(net.state_dict(),strict=True)
            fresh.check_tied()
            self.assertTrue(torch.equal(net(x,p,1),fresh(x,p,1)))


if __name__=="__main__":
    unittest.main()
