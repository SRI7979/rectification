"""CPU golden for the optional vLLM grouped-owner quality adapter on real saved activations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"phase8/codec"))
import live
import packets
from grouped import Adapter


def records(root,model,l):
    cache=Path.home()/"Library/Caches"
    sub="rectification-phase4/pairs/dev/batch00" if model=="olmoe" else "rectification-phase5/algorithm-traces/granite/dev"
    p=cache/sub/f"{l:02}.safetensors";f=load_file(str(p))
    idx=torch.linspace(0,len(f["rows"])-1,17).round().long()
    return {k:v[idx] for k,v in f.items()}


def wire_dispatch(x,k,ids,g,src,ranks,l,nexp):
    if k=="bf16":return x.clone()
    # Reference serializer checks each row's sender and transmitted route list.
    result=x.clone()
    for i in range(len(x)):
        rank=ranks[i].item()
        owned=ids[i]//(nexp//8)==rank
        if src[i]==rank:continue
        eid=ids[i,owned][None];gate=g[i,owned][None]
        if not owned.any():
            # Dense modular adapters expose even inactive dispatch rows. An inert valid
            # route header makes the reference wire emit the same activation-only Q/DQ.
            eid=torch.tensor([[rank*(nexp//8)]]);gate=torch.zeros(1,1,dtype=torch.bfloat16)
        # Manufacture a unique row key with the supplied physical home; this is local ABI data.
        r=torch.tensor([8*i+int(src[i])]);s=torch.tensor([rank])
        codec=packets if k in packets.FORMATS else packets.legacy
        raw=codec.encode(x[i:i+1],eid,gate,gate[:,:0],r,s,l,k)
        result[i]=codec.decode(raw,l,x.shape[1],nexp)[2][0]
    return result


def reference(partial,ids,g,home,rank,kind,predict,weights,l,nexp):
    n,w=partial.shape;result=torch.zeros(n,w);owner_pred=torch.zeros(n,w)
    active=(ids//(nexp//8)==rank).any(1)
    local=active&(home==rank);remote=active&~local
    result[local]=partial[local].float()
    if not remote.any():return result,owner_pred
    ix=torch.where(remote)[0];q=partial[ix].float();row=8*ix+home[ix]
    s=torch.full_like(row,rank)
    pred=torch.zeros_like(q)
    if predict:
        assert predict=="route"
        for i,t in enumerate(ix):
            for j,e in enumerate(ids[t].tolist()):
                if e//(nexp//8)==rank:pred[i]+=weights[e].float()*g[t,j].float()
    resid=q-pred
    if kind=="fit4":
        arm=live.prior.METHODS["fp8_ordinary4"].codec
        msg=live.ENCODE(resid,arm,row,s,l);restored=live.DECODE(msg,arm,w,l)
    elif kind=="fp8":
        g0=g[ix,:0]
        msg=packets.legacy.encode(resid.bfloat16(),g0.long(),g0,g0,row,s,l,"fp8",True)
        restored=packets.legacy.decode(msg,l,w,nexp,True)[2].float()
    elif kind=="bf16":restored=resid.bfloat16().float()
    else:raise ValueError(kind)
    result[ix]=pred+restored;owner_pred[ix]=pred
    return result,owner_pred


@torch.inference_mode()
def check(model):
    benchmark=ROOT/"phase8/design";choice=json.loads((benchmark/"selection"/f"{model}.json").read_text())["roles"]
    table=json.loads((benchmark/"methods"/f"{model}.json").read_text());nexp=64 if model=="olmoe" else 32
    seen=set();counts={"dispatch_active_rows":0,"return_local_active":0,"return_remote_active":0,"return_inactive":0,
                        "distinct_layer_role_calls":0,"max_abs_error":0.}
    for l in range(len(table[choice["finalist"]])):
        data=records(ROOT,model,l)
        x=data["h"];ids=data["experts"].long();g=data["gates"]
        d=x.shape[1];home=data["rows"].long()%8
        raw=data["raw"];n=len(x)
        factors_file=ROOT/"phase4"/("prediction_results" if model=="olmoe" else "granite_results")/"models/mean"/f"{l:02}.safetensors"
        mean=load_file(str(factors_file))["b"]
        for role in ("reference","primary","ordinary","finalist"):
            sp=table[choice[role]][l]
            # Exercise every frozen layer including a layer whose ordinary/primary aliases another arm.
            adapter=Adapter(model,role,ROOT,l)
            for rank in range(8):
                owner=ids//(nexp//8)==rank;active=owner.any(1);remote=home!=rank
                grouped=((raw*g[:,:,None]).float()*owner[:,:,None]).sum(1).bfloat16()
                # Unowned rows can contain arbitrary scratch. The final accumulator must zero them.
                grouped[~active]=3.
                expected=wire_dispatch(x,sp["dispatch"],ids,g,home,torch.full((n,),rank),l,nexp)
                actual_x=adapter.dispatch(x.clone(),home.clone(),rank)
                assert actual_x.shape==x.shape and actual_x.dtype==torch.bfloat16
                assert torch.equal(actual_x,expected),(model,l,role,rank,"dispatch")
                expected_y,predict=reference(grouped,ids,g,home,rank,sp["return"],sp["pred"],mean,l,nexp)
                owner=adapter.owner_single(ids.clone(),g.clone(),home.clone(),rank)
                assert torch.equal(predict,owner),(model,l,role,rank,"owner prediction")
                actual_y=adapter.combine(grouped.clone(),ids.clone(),g.clone(),home.clone(),rank)
                assert actual_y.dtype==torch.float32 and actual_y.shape==(n,d)
                difference=float((expected_y-actual_y).abs().max())
                counts["max_abs_error"]=max(counts["max_abs_error"],difference)
                if difference:raise AssertionError((model,l,role,rank,"combine max abs",difference))
                counts["dispatch_active_rows"]+=int(active.sum())
                counts["return_local_active"]+=int((active&~remote).sum())
                counts["return_remote_active"]+=int((active&remote).sum())
                counts["return_inactive"]+=int((~active).sum())
                seen.add((sp["dispatch"],sp["return"],str(sp["pred"])))
            counts["distinct_layer_role_calls"]+=1
    for k in ("return_local_active","return_remote_active","return_inactive"):assert counts[k]>0
    return {"model":model,"all_remote_dispatch_rows_checked":True,"independent_owner_prediction_checked":True,"registered_layer_actions":[list(v) for v in sorted(seen)],**counts}


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,default=HERE/"adapter_golden.json")
    a=parser.parse_args();torch.set_num_threads(1)
    vals={m:check(m) for m in ("olmoe","granite")}
    files=[HERE/"grouped.py",Path(__file__).resolve(),ROOT/"phase8/codec/packets.py"]
    vals["source_sha256"]={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    a.output.write_text(json.dumps(vals,indent=2)+"\n")
    print(vals)
