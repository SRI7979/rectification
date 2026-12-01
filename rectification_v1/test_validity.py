"""Regression checks for unequal-length benchmark passages and clustered comparisons."""
import unittest

import numpy as np
import torch

from analyze import paired
from method import Arm,State


class Validity(unittest.TestCase):
    def test_right_padding_and_pass_reset(self):
        torch.manual_seed(36)
        mask=torch.tensor([[True]*3+[False]*5,[True]*7+[False]])
        a=Arm("rect",4,gain=.75,storage="q8")
        states=[State(a,mask) for _ in range(2)]
        for depth in range(3):
            ids=torch.randn(16,64).topk(8).indices
            values=torch.randn(16,8,128).bfloat16()
            other=values.clone();other[~mask.flatten()]+=1000
            for s in states:s.record(None,ids)
            o,z=(s.combine(v,ids,64) for s,v in zip(states,[values,other]))
            self.assertTrue(torch.equal(o,z))
            self.assertFalse(o[~mask.flatten()].any())
            layer=states[0].layers[-1]
            for i in range(2):
                remote=local=0
                for t in torch.where(mask[i])[0].tolist():
                    senders=set((ids[i*8+t]//8).tolist())
                    remote+=len(senders-{t%8});local+=int(t%8 in senders)
                self.assertEqual(int(layer["remote"][i]),remote)
                self.assertEqual(int(layer["local"][i]),local)
            if depth==0:
                first=(ids.clone(),values.clone(),o.clone())
        fresh=State(a,mask);fresh.record(None,first[0])
        self.assertTrue(torch.equal(fresh.combine(first[1],first[0],64),first[2]))

    def test_cluster_ratio_bootstrap(self):
        # Two windows from one article, one from another, unequal target counts.
        def item(i,c,n,l):
            return dict(id=str(i),cluster=c,tokens=n,nll_sum=l,correct=0,logit_sse=0,
                        n_logits=n,route_changed=0,route_total=n)
        left=[item(0,"a",2,3),item(1,"a",8,9),item(2,"b",20,30)]
        right=[item(0,"a",2,2),item(1,"a",8,8),item(2,"b",20,20)]
        r=paired(left,right)
        self.assertAlmostEqual(r["delta_nll"],.4)
        # Resampling cluster a twice gives .2; b twice gives .5.
        np.testing.assert_allclose([r["nll_lo"],r["nll_hi"]],[.2,.5])


if __name__=="__main__":unittest.main()
