"""Synthetic CPU-only checks. No archived predictions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from attention import baseline_features as f


def sample():
    n = 8
    ids = np.arange(n).astype(str)
    groups = np.arange(n)//2
    codes = np.arange(n)
    low = np.broadcast_to((codes & 2)>0,(9,3,n)).copy()
    low[0] = codes>=4
    deep = np.broadcast_to((codes & 1)>0,low.shape).copy()
    deep[0] = low[0]
    def logits(hits):
        return np.eye(4,dtype=np.float32)[(~hits).astype(int)]
    a = dict(ids=ids,gold=np.zeros(n,int),groups=groups,seeds=np.array(f.SEEDS),
             arms=np.array(f.ARMS),low=logits(low),deep=logits(deep))
    text = dict(tokens=codes+20,conditions=codes,question=np.full(n,"其他"))
    meta = dict(run_id="fixture",n=n,split="dev",arms=f.ARMS,seeds=f.SEEDS,budgets=f.BUDGETS,stems=4)
    index = [dict(example_id=i,answer=0,stem_group=g) for i,g in zip(ids,groups)]
    return a,text,meta,index


class FeaturesTest(unittest.TestCase):
    def test_alignment(self):
        a,_,meta,index = sample()
        f.validate(a,meta,index,"fixture")
        for key in ("ids","groups","arms","seeds"):
            with self.assertRaises(ValueError):
                f.validate({**a,key:a[key][::-1]},meta,index,"fixture")
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            np.savez(root/"scores.npz",**a)
            f.write(root/"summary.json",dict(meta,scores_sha256="bad"))
            with self.assertRaisesRegex(ValueError,"checksum"):
                f.load(root,"fixture",index)

    def test_effects(self):
        a,text,_,_ = sample()
        b,l,d = [a[k][i].argmax(-1)==0 for k,i in (("low",0),("low",1),("deep",1))]
        code,eff=f.decompose(b,l,d)
        np.testing.assert_array_equal(code[0],np.arange(8))
        self.assertEqual(eff[0,1].tolist(),[0,1,1,0,1])
        self.assertEqual(eff[0,6].tolist(),[0,-1,-1,-1,0])
        e=f.events(b,l,d)
        self.assertEqual(e["new001"].sum(),3)
        self.assertEqual(e["damage110"].sum(),3)
        self.assertEqual(f.overlap("s","fix",f.SEEDS,e["self_fix"])["jaccard"],1.)
        x=f.estimates(code==1,eff,a["groups"],25)
        self.assertEqual((x["items"],x["exposures"],x["deep_b0_pp"],x["deep_b0_hi"]),(1,3,100.,None))
        x=f.estimates((code==1)|(code==3),eff,a["groups"],25)
        self.assertEqual(x["deep_b0_lo"],100.)

    def test_export(self):
        a,text,_,_=sample()
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"report"
            meta = f.export(out,"fixture","unit",a,text,{},reps=12)
            self.assertEqual(f.read(out/"summary.json"),meta)
            self.assertEqual({r["feature"] for r in meta["strata"]},
                {"all","tokens","conditions","question","b0_conf","b0_gap","k1_conf","k1_gap"})
            self.assertIn("E0,new001,1,0,111,3",(out/"repeat_ids.csv").read_text())
            with self.assertRaises(FileExistsError):
                f.export(out,"fixture","unit",a,text,{})
