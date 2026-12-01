import sys
sys.dont_write_bytecode=True
from pathlib import Path
import unittest

import numpy as np
import torch

from method import Arm,State,Store,encode,width_bytes,HEADER
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"olmoe"))
from communication import ForwardState


class Audit(unittest.TestCase):
    def test_independent_scalar_oracle(self):
        rng=np.random.default_rng(481)
        for b in (1,2,4):
            for g in (16,32,64,128):
                for codec in (["sign"] if b==1 else ["sym","affine"]):
                    a=rng.normal(size=(2,128)).astype('f');a[0,:16]=0
                    expected=[];packet=bytearray(HEADER.pack(0,2,0,1,b,g.bit_length()-1,2,128,0))
                    for x in a[0].reshape(-1,g):
                        if b==1:
                            scale=np.float16(np.mean(np.abs(x)));codes=x>=0;v=(codes.astype(int)*2-1)*float(scale)
                        elif codec=='sym':
                            limit=2**(b-1)-1;scale=np.float16(max(abs(x))/limit) or np.float16(1)
                            q=np.round(x/float(scale)).clip(-limit,limit);codes=q.astype(int)+limit
                            v=q*float(scale)
                        else:
                            limit=2**b-1;scale=np.float16((max(x)-min(x))/limit) or np.float16(1)
                            z=-min(x)/float(scale);z=np.float16(round(z) if min(x)<0<max(x) else z)
                            codes=np.round(x/float(scale)+float(z)).clip(0,limit).astype(int)
                            v=(codes-float(z))*float(scale);packet.extend(z.tobytes())
                        packet.extend(scale.tobytes())
                        bits=((np.asarray(codes).astype(int)[:,None]>>np.arange(b))&1).astype('B')
                        packet.extend(np.packbits(bits.flatten(),bitorder="little").tobytes())
                        expected.extend(v)
                    assert len(packet)==sum(width_bytes(b,g,codec,2,128))
                    np.testing.assert_allclose(encode(torch.from_numpy(a),b,g,codec,2)[0],expected,atol=1e-6)

    def test_routing_and_recurrences(self):
        torch.manual_seed(74);mask=torch.ones(2,8,dtype=torch.bool)
        for mode,gain in (("plain",0),("rect",0),("rect",.25),("rect",1),("echo",.75)):
            arm=Arm(mode,4,gain=gain,storage="none" if mode=="plain" else "fp32",scale_bytes=4)
            science=State(arm,mask)
            original=ForwardState("ledger" if gain==1 else "plain",8,4)
            records={};counts=0
            for layer in range(4):
                ids=torch.randn(16,64).topk(8).indices
                values=torch.randn(16,8,128).bfloat16()
                science.record(None,ids);actual=science.combine(values,ids,64)
                sums=torch.zeros(16,128)
                for t in range(16):
                    for sender in sorted(set((ids[t]//8).tolist())):
                        key=(t,sender)
                        y=values[t,ids[t]//8==sender].float().sum(0).bfloat16().float()
                        if sender==t%8:sums[t]+=y;continue
                        counts+=1
                        old=records.get(key,(torch.zeros_like(y),torch.zeros_like(y)))
                        c=.35*old[0]+.65*old[1] if mode=="echo" else old[0]
                        u=y+gain*c;groups=u.numpy().reshape(-1,32)
                        scale=np.abs(groups).max(1,keepdims=True)/7;scale[scale==0]=1
                        q=torch.tensor((np.rint(groups/scale).clip(-7,7)*scale).ravel())
                        er=u-q
                        records[key]=(.7*old[0]+.3*er,.3*old[1]+.7*er) if mode=="echo" else (er,er)
                        sums[t]+=q
                assert torch.equal(actual,sums.bfloat16())
                if gain in (0,1):assert torch.equal(actual,original.combine(values,ids,64))
            assert counts==sum(int(x["remote"].sum()) for x in science.layers)

    def test_stores(self):
        keys=torch.tensor([1,2,8,16,25])
        src=torch.randn(len(keys),128)
        for kind in ('fp32','bf16','q8','sparse'):
            store=Store(kind,16,8,128)
            assert not store.get(keys).any()
            actual=store.put(keys,src);assert torch.equal(store.get(keys),actual)
            assert (actual-src).square().mean().sqrt()<.02
            store.put(torch.tensor([3]),src[:1]);assert torch.equal(store.get(keys),actual)
            if kind=="q8":assert store.nbytes==16*7*(128+4)


if __name__=="__main__":unittest.main()
