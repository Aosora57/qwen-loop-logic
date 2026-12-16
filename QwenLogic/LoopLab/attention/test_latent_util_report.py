"""Only synthetic CPU arrays, generated ledgers and temporary archives."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_util_report as r


def raw(n,correct):
    return np.eye(4,dtype=np.float32)[(np.arange(n)>=correct).astype(int)]


def fixture(arms):
    n = 1562
    rows = [dict(example_id=str(i),stem_group=i%1546,answer=0) for i in range(n)]
    values,rec = {"B0@1":raw(n,1003)},{}
    for i,arm in enumerate(("B0","T1C","V3D",*arms)):
        end = {"B0":1003,"T1C":1020,"V3D":1016,"V41A":1020,"V41T":1019,
               "V42A":1021,"V42B":1028,"V42U":1027,"V42T":1000}[arm]
        ks = [1] if arm=="B0" else r.KS
        for k in ks:
            values[f"{arm}@{k}"] = raw(n,end if k==3 or arm=="B0" else 1100)
            if arm in r.AUX:
                values[f"{arm}.aux@{k}"] = raw(n,1400)
        if arm in r.LATENT or arm=="V3D":
            values[arm+".init"] = raw(n,900)
        totals = dict(grad_mean=1.,forward_flops=100,layer_tokens=123,classifier_grad=dict(
            weight=dict(mean=1.),bias=dict(mean=1.)),token_grad=dict(mean=[1.]*8),aux_ce=1.)
        resource = dict(history=[dict(dev=dict(correct=end))]*3,chosen=1,new_params=0,costs=totals,
                        train_card=3,train_seconds=10.,train_peak_gib=2.,eval_card=4,
                        latency={str(k):dict(ms_per_sample=1.,peak_gib=2.,seconds=1.562) for k in ks},
                        new_param_delta={"classifier.weight":1.},tokens=dict(relative_delta=[1.]*8),
                        effect=dict(changed_answers=1))
        rec[arm] = resource
    return rows,values,rec


def trace(arm,batches):
    latent,linear = arm in r.LATENT,arm in r.CLASSIFIER
    exp = r.v3.expected_steps("V3D",batches,42) if latent else r.cost.expected("U1E",batches,42)
    g = dict(weight=.1,bias=.2) if linear else {}
    z = [.1]*8 if latent else []
    steps = [dict(x,loss=1.,grad_norm=1.,partition_k=0,recompute_layer_tokens=x["layer_tokens"],
                  recompute_flops=x["forward_flops"],token_grad=z,token_grad_clipped=z,token_bf16_changed=z,
                  token_update=z,classifier_grad=g,classifier_grad_clipped=g,classifier_update=g,
                  aux_ce=.5 if arm in r.AUX else 0.) for x in exp]
    history = [dict(epoch=i+1,start_step=i*267+1,end_step=(i+1)*267,peak=1.,seconds=1.,
                    **r.cost.aggregate(steps[i*267:(i+1)*267])) for i in range(3)]
    return dict(steps=steps,history=history,total_seconds=3.,peak_gib=1.,updates=801,selection_k=3,
                smoke=False,short=False,micro_scale=1.,train_tokens=2492412,**r.cost.aggregate(steps),
                master=dict(dtype="float32",verified=True,token_index=0 if latent else None))


class Report(unittest.TestCase):
    def test_source_cards(self):
        self.assertEqual(set(r.SOURCE_CARDS),set(range(3,8)))
        for i,uuid in r.SOURCE_CARDS.items():
            card = dict(physical_index=i,uuid=uuid)
            env = dict(physical_card=card,visible_devices_env=uuid)
            r.verify_card(env)
            for other in range(3,8):
                if other!=i:
                    with self.assertRaisesRegex(ValueError,"UUID"):
                        r.verify_card(dict(env,physical_card=dict(card,physical_index=other)))
            for visible in ("",str(i),uuid+",0","GPU-unknown"):
                with self.assertRaisesRegex(ValueError,"UUID"):
                    r.verify_card(dict(env,visible_devices_env=visible))
            with self.assertRaisesRegex(ValueError,"UUID"):
                r.verify_card(dict(env,physical_card=dict(card,uuid="GPU-unknown")))
            for bad in (2,8,-1,str(i),float(i),None):
                with self.assertRaisesRegex(ValueError,"index"):
                    r.verify_card(dict(env,physical_card=dict(card,physical_index=bad)))
        with self.assertRaisesRegex(ValueError,"Missing"):
            r.verify_card({})

    def test_protocol(self):
        from attention import latent_util_model as m
        for arm in r.ARMS:
            self.assertEqual(m.ARMS[arm],r.spec(arm))
        self.assertEqual(len(r.classifier_init()["weight"]),64)

    def test_ledger(self):
        batches = [[11,13],[50],[100,200]]
        for arm in r.ARMS:
            t = trace(arm,batches)
            cfg = dict(arm=arm,checkpoint=True)
            costs = r.ledger(t,cfg,batches)
            self.assertEqual(costs["layer_tokens"],costs["recompute_layer_tokens"])
            t["steps"][500]["recompute_layer_tokens"] += 1
            with self.assertRaisesRegex(ValueError,"recompute"):
                r.ledger(t,cfg,batches)
            t["steps"][500]["recompute_layer_tokens"] -= 1
            t["steps"][133]["microbatches"][0]["valid_tokens"] += 1
            with self.assertRaisesRegex(ValueError,"microbatches"):
                r.ledger(t,cfg,batches)

    def test_candidates(self):
        n = 12
        y = np.zeros(n,dtype=int)
        rows = [dict(example_id=str(i),answer=0) for i in range(n)]
        z = np.stack([raw(n,4),raw(n,8),raw(n,8)],axis=1)
        history = []
        for i in range(3):
            s = r.ranks.metrics(r.ranks.rank_scores(z[:,i],y))
            history.append(dict(selected=i!=2,dev=dict(n=n,correct=s["rank_counts"][0],nll=s["nll"],
                                                        brier=s["brier"],pct=100*s["top1"])))
        t = dict(history=history,chosen=2,chosen_step=534)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"c.npz"
            np.savez(path,ids=[row["example_id"] for row in rows],gold=y,steps=r.v3.CUTS,budget=3,logits=z)
            r.verify_candidates(t,path,rows,z[:,1])
            with self.assertRaisesRegex(ValueError,"chosen"):
                r.verify_candidates(dict(t,chosen=3),path,rows,z[:,1])
            with self.assertRaisesRegex(ValueError,"replay"):
                r.verify_candidates(t,path,rows,z[:,0])

    def test_no_bypass(self):
        scores = np.eye(4,dtype=np.float32)
        rows = [dict(example_id=str(i),answer=i) for i in range(4)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"aux_dev.npz"
            np.savez(path,ids=list("0132"),gold=np.arange(4),logits=np.stack([scores]*3,axis=1))
            with self.assertRaises(ValueError):
                r.load_scores(path,rows,r.KS)
            with self.assertRaises(ValueError):
                r.build("run",["V41A"],"../bad")
            with self.assertRaises(ValueError):
                r.build("run",["V41A","V41A"],"aux42")

    def test_all_and_gate(self):
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,"ROOT",Path(tmp)),patch.object(
                r,"load",side_effect=lambda run,arms:fixture(arms)):
            path = r.build("run",r.ARMS,"aux42")
            s = r.read(path.parent/"summary.json")
            self.assertFalse(s["gate"]["V41A"]["eligible"])
            self.assertFalse(s["gate"]["V41T"]["eligible"])
            self.assertTrue(s["gate"]["V42A"]["eligible"])
            self.assertFalse(s["gate"]["V42U"]["priority"])
            self.assertTrue(s["gate"]["V42B"]["priority"])
            self.assertEqual(s["pairs"]["V41A.aux@3−V41A@3"]["fixed"],380)
            self.assertEqual(s["persistent"]["T1C"]["all_wrong"],462)
            self.assertEqual(s["interactions"]["(V41A−V3D)−(V41T−T1C) K3"]["net"],5)
            self.assertEqual(s["files"]["report.md"],r.digest(path))
            with np.load(path.parent/"predictions.npz") as f:
                self.assertEqual(f["persistent"].shape,(1562,10))
                self.assertEqual(f["logits"].shape[0],1562)
            with self.assertRaisesRegex(ValueError,"existing"):
                r.build("run",r.ARMS,"aux42")


if __name__=="__main__":
    unittest.main()
