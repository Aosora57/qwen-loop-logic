"""CPU-only synthetic checks of U1B replication."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compute_replication as r


def fixture():
    groups = np.array([0,0,1,2])
    data,resources = {},{}
    for arm,alias in r.ARMS.items():
        values,rec = [],[]
        for i,seed in enumerate(r.SEEDS):
            hits = (3-i if arm == "U1B" else 2)
            pred = np.array([0]*hits+[1]*(4-hits))
            scores = r.audit.ranks.rank_scores(np.eye(4)[pred],np.zeros(4,dtype=int))
            values.append(scores)
            h = [dict(dev=dict(n=4,correct=k,nll=1.,brier=.5)) for k in [0,hits,0]]
            cost = r.audit.aggregate(list(r.audit.expected(alias,[[1,3],[5],[6,7]],seed)))
            rec.append(dict(seed=seed,arm=arm,history=h,chosen=2,train_seconds=1.,costs=cost,
                            eval_card=4,train_card=3,train_peak_gib=2.,
                            latency={str(r.audit.MAIN[alias]):dict(ms_per_sample=1.,peak_gib=2.)}))
        data[arm] = r.audit.ranks.stack(values)
        resources[arm] = rec
    return data,resources,groups


class Replication(unittest.TestCase):
    def test_seeds(self):
        import compute_train as trainer
        batches = [[3],[7,9],[20],[50],[52],[54]]
        for seed in r.SEEDS:
            actual = list(r.audit.expected("U1B",batches,seed))
            plan = trainer.schedule("U1B",seed,len(batches),1831)
            self.assertEqual([(v["batch"],v["budgets"]) for v in actual],list(plan))
            if seed==42:
                self.assertEqual(actual,list(r.audit.expected("U1B",batches)))
            else:
                self.assertNotEqual(actual,list(r.audit.expected("U1B",batches)))

    def test_save_once(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(r,"ROOT",Path(tmp)), patch.object(
                r,"load",return_value=fixture()):
            path = r.build("u101")
            summary = r.read(path.parent/"summary.json")
            self.assertEqual(summary["report_sha256"],r.digest(path))
            self.assertEqual(path.relative_to(tmp).as_posix(),"u101/reports/matched42-44/report.md")
            c = summary["cohorts"]
            pair = c["补跑 43–44"]["comparisons"]["T1C−U1B"]
            self.assertEqual((pair["fixed"],pair["spoiled"],pair["delta_pp"]),(1,0,12.5))
            self.assertEqual(pair["endpoint_net"],0)
            self.assertEqual(c["全部 42–44"]["comparisons"]["T1C−U1B"]["net"],0)
            self.assertEqual(summary["resources"]["U1B"][1]["selected_step"],1221)
            with self.assertRaises(FileExistsError):
                r.build("u101")
            with self.assertRaises(ValueError):
                r.build("../u101")

    def test_seed_swaps_and_selection(self):
        data,rec,g = fixture()
        rec["U1B"][0]["seed"] = 44
        with self.assertRaisesRegex(ValueError,"seed"):
            r.analyze(data,rec,g)
        rec["U1B"][0].update(seed=42,chosen=3)
        with self.assertRaisesRegex(ValueError,"chosen"):
            r.analyze(data,rec,g)


if __name__ == "__main__":
    unittest.main()
