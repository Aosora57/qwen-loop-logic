"""Synthetic CPU checks for the independent holdout."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

if __package__:
    from . import unseen_logic as u
else:
    import unseen_logic as u


def row(i, **kw):
    r = dict(example_id=str(i), text=f"题目{i}", question="为何", answer=0, options=list("甲乙丙丁"))
    r.update(kw)
    return r


class Holdout(unittest.TestCase):
    def test_filters(self):
        a = "".join(chr(20000+i) for i in range(64))
        long = ["第"+c+"个内容较长" for c in "甲乙丙丁"]
        candidates = [row(0,text=a),row(1),row(2,text="题 目１！"),row(3,options=long),row(4),row(5)]
        refs = {"old":[row(6,text=a+"题"),row(7,options=long[::-1])]}
        keep,drop = u.screen(candidates,refs,{"4"})
        self.assertEqual(keep,[row(5)])
        tags = [{s.split(":")[0] for s in d["reasons"]} for d in drop]
        self.assertTrue({"containment","prefix48","jaccard"} <= tags[0])
        self.assertIn("same_stem",tags[1] & tags[2])
        self.assertIn("same_options",tags[3])
        self.assertEqual(tags[4],{"git_id"})
        bad = row(7,text="如下图，正确答案为Ｂ",options=["","甲","甲","丁"])
        self.assertEqual(set(u.defects(bad)),{"answer_leak","figure","missing_option","duplicate_option"})
        self.assertIn("missing_option",u.defects(row(4,options=list("ABCD"))))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"hold"
        self.rows = [row(i) for i in range(8)]
        self.meta = u.seal(self.root,self.rows,[dict(example_id=str(i),reasons=["figure"]) for i in range(8,474)],
                           dict(credit="synthetic",raw_sha256=u.RAW,raw_md5=u.RAW_MD5))

    def test_blind(self):
        root = self.root
        (root/"sealed/labels.json").unlink()
        rows,_ = u.prompts(root)
        self.assertTrue(all(set(r)==set(u.FIELDS) for r in rows))
        with self.assertRaisesRegex(ValueError,"five"):
            u.report(root)
        with self.assertRaises(FileExistsError):
            u.seal(root,self.rows,[],{})
        (root/"prompts.json").unlink()
        u.write(root/"prompts.json",self.rows)
        with self.assertRaisesRegex(ValueError,"changed"):
            u.prompts(root)
        for run in ["../bad","u001","decision01"]:
            with self.assertRaises(ValueError):
                u.root_for(run)

    def test_single_forward(self):
        import torch
        seen = []
        class Model(torch.nn.Module):
            def forward(self,x,pos,k):
                seen.append(k)
                return x+k
        batches = [(torch.ones(2,4),None,torch.tensor([1,0]))]
        z,cost = u.predict(Model(),batches,2,[1,2,3])
        self.assertEqual(seen,[1,2,3])
        self.assertEqual(cost["3"]["layer_tokens"],8*36)
        self.assertEqual(z[0,:,0].tolist(),[2,3,4])

    def test_report(self):
        from short_joint_witness import GPU3
        root = self.root
        for seed in u.SEEDS:
            for arm,ks in u.ARMS.items():
                path = u.cell(root,arm,seed)
                path.mkdir(parents=True)
                z = np.zeros((8,len(ks),4),np.float32)
                times = {}
                for j,k in enumerate(ks):
                    bit = 4 if arm=="B0" else (2 if k==1 else 1)
                    z[np.arange(8),j,((np.arange(8)&bit)==0).astype(int)] = 1
                    d = 28+4*(k-1)
                    times[str(k)] = dict(depth=d,layer_tokens=100*d,peak_gib=1.,batch_count=1,
                                         seconds=.008,ms_per_sample=1.)
                np.savez(path/"predictions.npz",logits=z,ids=[r["example_id"] for r in self.rows],budgets=ks)
                u.write(path/"summary.json",dict(arm=arm,run_id=root.name,seed=seed,budgets=ks,n=8,
                        ids_sha256=self.meta["ids_sha256"],manifest_sha256=u.digest(root/"manifest.json"),
                        predictions_sha256=u.digest(path/"predictions.npz"),precision={},warmup_batches=0,
                        card=dict(uuid=GPU3,physical_index=3),valid_tokens=90,padded_tokens=100,latency=times))
        lock = dict(arms={a:dict(precision={}) for a in u.ARMS})
        with patch.object(u,"lock_info",return_value=lock), patch.object(u,"checkpoint",return_value=(None,{})):
            with redirect_stdout(io.StringIO()):
                u.report(root)
            data = u.read(root/"reports/unseen/summary.json")["results"]
            self.assertEqual(set(data["五种子"]["events"]["counts"].values()),{5})
            self.assertEqual(data["新两种子"]["changes"]["K3-B0"]["net"],0)
            with self.assertRaisesRegex(ValueError,"already"):
                u.report(root)
            (path/"predictions.npz").write_bytes(b"x")
            with self.assertRaises(ValueError):
                u.predictions(root,self.rows,self.meta)


if __name__ == "__main__":
    unittest.main()
