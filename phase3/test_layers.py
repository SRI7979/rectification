"""Full-logit and route equality against independent upstream model() execution."""
from common import CACHE,OUT,dev_items,locked,runner,seed_model
from live import State
from stages import native,v1cr
from layers import streams,records
from communication import instrument
import torch
@torch.inference_mode()
def check(model):
    batch=runner.Batch(model,dev_items(0,2,16),OUT)
    ref={}
    for a in (native,v1cr):
        s=State(a,batch.mask)
        with instrument(model,s):y=model(batch.ids,use_cache=False).logits
        ref[a]=(y,torch.stack(s.ids))
    for a,s,y,_ in streams(model,batch,[native,v1cr],State):
        assert torch.equal(y,ref[a][0]) and torch.equal(torch.stack(s.ids),ref[a][1])
        items=records(batch,s,y)
        assert all(i["layer_changed"][0]==0 for i in items)
    locked(OUT/"layer_parity.json",dict(tokens=32,arms=[native.key,v1cr.key],all_logits_exact=True,all_routes_exact=True))
    print("Layer-interleaved native and two-bit CR equal model() for all logits and all routes.")
if __name__=="__main__":check(seed_model(CACHE))
