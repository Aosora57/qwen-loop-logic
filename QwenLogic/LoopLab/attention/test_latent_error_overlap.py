"""Synthetic dev error membership and offline reporting checks."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import latent_error_overlap as r


class TestOverlap(unittest.TestCase):
    def test_sources(self):
        rows = list(r.sources("run",r.audit.ARMS))
        self.assertEqual([x[1] for x in rows[:5]],["t101"]*3+["u001"]*2)
        self.assertEqual([x[-1] for x in rows[:5]],list(range(42,47)))
        self.assertTrue(all(x[-1]==42 for x in rows[5:]))
        self.assertEqual([x[0] for x in rows[5:7]],["V3D","V3D2"])

    def test_masks(self):
        a = np.array([[1,1,1],[0,1,1],[1,1,0],[0,0,0]],bool)
        b = np.array([[0,1,1],[0,0,0],[0,1,0],[1,1,1]],bool)
        rows = {key:a.copy() for key in r.T1}
        rows.update(V3D=b,V3D2=a,V41A=b,V41T=a)
        result = r.analyze(rows)
        self.assertEqual(len(result["historical"]),10)
        self.assertEqual(len(result["controls"]),2)
        self.assertEqual(result["counts"]["V3D"],dict(k3=2,persistent=1))
        p = result["primary"][0]
        self.assertEqual(p["right"],"T1C/s42")
        self.assertEqual(p["k3"],dict(intersection=1,union=3,jaccard=1/3,only_left=1,only_right=1))
        self.assertEqual(p["persistent"]["jaccard"],0.)
        i,j = (result["labels"].index(key) for key in ["T1C/s42/persistent","V3D/K3"])
        self.assertEqual(result["intersection"][i][j],1)
        self.assertEqual(result["jaccard"][j][i],.5)
        np.testing.assert_array_equal(result["union"],np.array(result["union"]).T)
        rows["V41A"] = b[:-1]
        with self.assertRaisesRegex(ValueError,"mask"):
            r.analyze(rows)
        del rows[r.REF]
        with self.assertRaisesRegex(ValueError,"Missing"):
            r.analyze(rows)

    def test_empty_sets(self):
        a = np.zeros(5,bool)
        self.assertIsNone(r.pair(a,a)["jaccard"])
        self.assertEqual(r.pair(a,~a)["jaccard"],0.)

    def test_report(self):
        def cell(run,arm,seed,rows,lock):
            x = np.zeros((len(rows),3),bool)
            x[:546 if arm=="V3D" else 542,2] = True
            return x,dict(seed=seed,run_id=run,arm=arm)
        synthetic = [dict(example_id=str(i)) for i in range(1562)]
        with tempfile.TemporaryDirectory() as tmp,patch.object(r,"ROOT",Path(tmp)),patch.object(
                r.audit.ranks.report,"index_rows",return_value=synthetic),patch.object(
                r.audit.old,"locked",return_value={}),patch.object(r,"cell",side_effect=cell):
            path = r.build("run",r.audit.ARMS,"overlap42")
            data = r.read(path.parent/"summary.json")
            self.assertEqual(len(data["labels"]),26)
            self.assertEqual(data["report_sha256"],r.digest(path))
            self.assertEqual(data["primary"][0]["k3"]["only_left"],4)
            with self.assertRaisesRegex(ValueError,"existing"):
                r.build("run",r.audit.ARMS,"overlap42")
            for arms,tag in [(["V41A","V41A"],"bad"),(["B0"],"wrong"),(["V42U"],"../test")]:
                with self.assertRaises(ValueError):
                    r.build("run",arms,tag)


if __name__=="__main__":
    unittest.main()
