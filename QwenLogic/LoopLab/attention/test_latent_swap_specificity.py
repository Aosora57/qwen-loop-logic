"""Artificial score and pairing fixtures. No archive or model access."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from attention import latent_swap_specificity as t


def synthetic():
    i = np.arange(32)
    y = i%4
    native = np.eye(4,dtype=np.float32)[y]
    data = dict(ids=i.astype(str),groups=i,gold=y,lengths=100+i//8,native=native,
                points=t.replay.s.POINTS,kinds=t.replay.s.swap.KINDS,modes=t.replay.s.MODES)
    data["donors"] = t.replay.s.swap.pairs(data["lengths"],i,y)
    z = np.tile(native,(5,4,2,1,1))
    for j in (1,3):
        z[1,j] = native[data["donors"][j]]
    return dict(data,scores=z)


class Specificity(unittest.TestCase):
    def test_counts_and_wrong_direction(self):
        y = np.zeros(3,int)
        target = np.ones(3,int)
        old = np.eye(4)[[0,1,2]]
        new = np.eye(4)[[1,2,3]]
        table,f = t.frequencies(y,target)
        d = t.effects(old,new,y,target,f,True)
        np.testing.assert_equal(d["net"],[1,-1,0])
        np.testing.assert_equal(d["net_other"],[0,.5,0])
        np.testing.assert_equal(d["net_excess"],[1,-1.5,0])
        np.testing.assert_allclose(d["prob_adjusted"],0)
        np.testing.assert_allclose(d["prob_excess"],(np.e-1)/(np.e+3)*d["net_excess"])
        self.assertEqual(table[0,1],3)
        with self.assertRaises(ValueError):
            t.effects(old,new,y,y,f,True)

    def test_no_specificity_from_nonspecific_error(self):
        y = np.zeros(6,int)
        d = np.array([1,2,3,1,2,3])
        _,group = t.strata(np.ones(6,int),y)
        self.assertEqual(len(set(group)),1)
        table,f = t.frequencies(group,d)
        np.testing.assert_equal(table[0],[0,2,2,2])
        # Every recipient switches to B, regardless of the donor's answer.
        fx = t.effects(np.eye(4)[y],np.eye(4)[y+1],y,d,f,True)
        self.assertAlmostEqual(fx["net"].mean(),1/3)
        for key in ("net_excess","net_adjusted","prob_excess","prob_adjusted"):
            self.assertAlmostEqual(fx[key].mean(),0.)

    def test_matched_seed_aggregation(self):
        a,b,c = synthetic(),synthetic(),synthetic()
        b["scores"][1] = b["native"]
        s = t.analyze({42:a,43:b,44:c})
        self.assertEqual(len(s["rows"]),20)
        r = {tuple(x["seeds"]):x["effect"]["net"] for x in s["rows"] if
             x["mode"]=="direct" and x["kind"]=="different"}
        self.assertEqual(r[43,44]["pp"],50.)
        self.assertAlmostEqual(r[42,43,44]["pp"],200/3)
        self.assertEqual(r[43,44]["ci95_pp"],[50.,50.])
        self.assertIn("净转入",t.render(s))
        json.dumps(s,allow_nan=False)
        c["donors"][1,0] += 1
        with self.assertRaisesRegex(ValueError,"Mismatched"):
            t.analyze({42:a,43:b,44:c})

    def test_do_not_overwrite(self):
        with TemporaryDirectory() as d,patch.object(t,"ROOT",Path(d)):
            for tag,seeds in (("dev42",[42]),("dev42-44",[42,43,44])):
                (Path(d)/"trial"/"reports"/tag).mkdir(parents=True)
                with self.assertRaisesRegex(ValueError,"existing"):
                    t.build("trial",seeds)


if __name__=="__main__":
    unittest.main()
