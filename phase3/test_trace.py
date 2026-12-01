"""Replay real expert slots through both independent combine implementations."""
from dataclasses import replace
import torch
from common import HERE
import method
from live import State
from stages import grouped,v1cr,v1plain,v1echo

def main():
    torch.set_num_threads(1)
    t=torch.load(HERE/"temporal_results/trace.pt",weights_only=True)
    for a in (grouped,v1plain,v1cr,v1echo,replace(v1cr,storage="q8")):
        base=method.Arm(a.method,a.bits,group=a.group,gain=a.gain,codec=a.codec,storage=a.storage)
        # Explicit 96-row mask preserves the original flattened token-home map.
        mask=torch.zeros(2,48,dtype=torch.bool);mask.view(-1)[t["tokens"]]=True
        older=method.State(base,mask); wire=State(a,mask)
        for i in range(16):
            val=torch.zeros(96,8,2048,dtype=torch.bfloat16);ids=torch.zeros(96,8,dtype=torch.long)
            val[t["tokens"]]=t["values"][i];ids[t["tokens"]]=t["ids"][i].long()
            older.record(None,ids);wire.record(None,ids)
            x=older.combine(val,ids,64);y=wire.combine(val,ids,64)
            assert torch.equal(x,y)
            for k in ("remote","payload","scales","header","revisits"):
                assert torch.equal(older.layers[-1][k],wire.layers[-1][k])
            assert older.state_bytes==wire.state_bytes
    print("Bitwise v1 parity on 16 real layers for grouped, ordinary, CR, Echo and INT8-state CR.")
if __name__=="__main__":main()
