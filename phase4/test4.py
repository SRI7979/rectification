"""Compare the new live path bit for bit to the frozen implementation."""
import torch
from dataclasses import replace
from environment4 import read,P3
from study4 import cr,dual,core,fitted,grouped,single
from live import State
from live4 import State4
from wire4 import encode4,decode4,parts4
def main():
    torch.set_num_threads(1);torch.manual_seed(1004)
    mask=torch.tensor([[1,1,1,1,1,1],[1,1,1,1,0,0]],dtype=torch.bool)
    for a in [grouped,*core,cr(fitted),dual(fitted),cr(core[1])]:
        ref=State(a,mask);new=State4(a,mask)
        for l in range(6):
            ids=torch.stack([torch.randperm(64)[:8] for _ in range(mask.numel())])
            y=torch.randn(mask.numel(),8,2048).bfloat16()
            for s in (ref,new):s.record(torch.ones_like(ids).bfloat16(),ids)
            assert torch.equal(ref.combine(y,ids,64),new.combine(y,ids,64))
            assert new.state_bytes==ref.state_bytes
    a=replace(fitted,codec="minmax");y=torch.tensor([[1.,2.,3.,4.]*512,[-1.]*2048])
    q=encode4(y,a,torch.arange(2),torch.tensor([1,2]),1)
    assert q.shape==(2,sum(parts4(a,2048))) and torch.equal(decode4(q,a,2048,1),y)
    assert single(fitted,0)==cr(fitted)
    print("Frozen grouped, fitted, rotated, CR and Echo outputs bitwise equal; min/max wire test passed.")
if __name__=="__main__":main()
