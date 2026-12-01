"""Independent small-state and packet-only correction checks."""
from pathlib import Path
import torch
from attribution import CappedLedger,conditional_decode,load_table,HERE
from codec import Arm,packet,decode,unpacked
from method import Store

def test_cap():
    gen=torch.Generator().manual_seed(909)
    levels=([1,2,3], [2,4], [], [1,3], [2,3,5], [], [5])
    for cap in (1,2,4,None):
        ledger=CappedLedger(cap,128);ref={};seen_write=seen_read=seen_drop=0.
        for l,idx in enumerate(levels):
            keys=torch.tensor(idx,dtype=torch.long)
            old,hit,drop,e=ledger.begin(l,keys)
            delivered=[]
            for i,k in enumerate(idx):
                h=(k in ref) and (cap is None or l-ref[k][0]<=cap)
                assert hit[i].item()==h
                if h:
                    delivered.append(k);assert torch.equal(old[i],ref[k][1]);seen_read+=old[i].double().square().sum().item()
                else:assert not old[i].any()
            for k in delivered:ref.pop(k)
            stale={k for k,(last,_) in ref.items() if cap is not None and l-last>=cap}
            assert stale==set(drop.tolist())
            for k,v in zip(drop.tolist(),e.tolist()):
                assert abs(v-ref.pop(k)[1].double().square().sum().item())<1e-12
                seen_drop+=v
            residual=torch.randn(len(idx),128,generator=gen)
            stored=ledger.commit(keys,residual)
            for i,k in enumerate(idx):
                # Independently encode two 64-channel rows.
                z=residual[i].reshape(2,64);s=(z.abs().amax(1)/127).half().float()
                q=(z/s[:,None].clamp_min(1e-25)).round().clamp(-127,127)*s[:,None]
                assert torch.equal(q.flatten(),stored[i])
                ref[k]=(l,q.flatten());seen_write+=q.double().square().sum().item()
            assert ledger.nbytes==len(ref)*(128+2*2+5)
        assert abs(seen_write-seen_read-seen_drop-ledger.terminal_energy())<1e-9

def test_decoder():
    arm=Arm(codec="offset")
    x=torch.randn(7,2048,generator=torch.Generator().manual_seed(19))
    rows=torch.arange(7);wire=packet(x,arm,rows,(rows+1)%8,4)
    table=load_table();assert table.shape==(16,4) and table.dtype==torch.float16
    base=decode(wire,arm,2048)
    assert torch.equal(conditional_decode(wire,arm,2048,4,torch.zeros_like(table)),base)
    q=conditional_decode(wire.copy(),arm,2048,4)
    import struct
    for i in (0,2,6):
        v=int.from_bytes(wire[i,16:528].tobytes(),"little")
        for j in (0,102,2047):
            c=(v>>(2*j))&3
            scale=struct.unpack_from("<e",wire[i].tobytes(),528+(j//32)*2)[0]
            delta=scale*table[4,c].item()
            assert q[i,j].item()==(base[i,j]+delta).item()
if __name__=="__main__":
    test_cap();test_decoder();print("Cap eviction, q8 state, conservation, empty layers and decoder-only bytes passed.")
