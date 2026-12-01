"""Verify frozen parity and parameter/cost accounting on both checkpoints."""
from dataclasses import replace
from unittest.mock import patch
import torch
from base import OUT,save
from fit import weightpath
from screen import pairs
from predict import weights
from live5 import AdaptiveState,arm
from live4 import State4
from study4 import fitted,cr
import prediction_api

@torch.inference_mode()
def compare(model):
    n=16;mask=torch.ones(1,n,dtype=torch.bool);mask[0,3]=False
    results={}
    for history in (False,True):
        reference=State4(replace(cr(fitted) if history else fitted,prediction="shared32",
                  method="single" if history else "plain",beta=.3 if history else 0.),mask)
        run=arm("shared32","on",history);candidate=AdaptiveState(run,mask,model)
        reset=AdaptiveState(run,mask,model)
        checks=[]
        for l in [0,1,2,3]:
            t,*_=pairs(model,"dev",l);ne=64 if model=="olmoe" else 32
            h=t["h"][:n];g=t["gates"][:n];ids=t["experts"][:n].long();v=t["raw"][:n]*g[:,:,None]
            for state in [reference,candidate,reset]:
                state.record(g,ids);state.h=h
            with patch.object(prediction_api,"weights",lambda name,layer:weights(model,name,layer)):
                y=reference.combine(v,ids,ne)
            z=candidate.combine(v,ids,ne);z2=reset.combine(v,ids,ne)
            assert torch.equal(y,z) and torch.equal(z,z2)
            left=reference.layers[-1];right=candidate.layers[-1]
            assert all(torch.equal(left[k],right[k]) for k in ("remote","encoded_bytes","direct_sse","source_sse","state_traffic","base_dispatch"))
            if history:
                assert torch.equal(reference.stores[0].data,candidate.stores[0].data) and torch.equal(reference.stores[0].scales,candidate.stores[0].scales)
            checks.append(dict(layer=l,exact_combine=True,exact_reset=True,exact_packet_and_cost_totals=True,
                  rows=int(left["remote"].sum()),state_bytes=candidate.state_bytes))
        results["single" if history else "plain"]=checks
    if model=="olmoe":
        # All eight selected experts can reside on the token home. This emits no return.
        layer=0
        t,*_=pairs(model,"dev",layer);h=t["h"][:1];g=t["gates"][:1]
        ids=torch.arange(8).reshape(1,8);v=t["raw"][:1]*g[:,:,None]
        cand=AdaptiveState(arm("shared32","energy"),torch.ones(1,1,dtype=torch.bool),model)
        cand.record(g,ids);cand.h=h
        local=cand.combine(v,ids,64)
        assert torch.equal(local,v.float().sum(1).bfloat16()) and cand.layers[0]["encoded_bytes"].sum()==0
        results["all_local"]=True
    return results
def cost(model):
    from safetensors.torch import load_file
    d,e,L=(2048,64,16) if model=="olmoe" else (1024,32,24)
    meta={}
    for name,r in [("mean",0),("shared8",8),("shared16",16),("shared32",32),("int8",32),("latent",32)]:
        name_on_disk="shared32" if name=="latent" else name
        paths=[weightpath(model,name_on_disk,l) for l in range(L)]
        stored=sum(v.nbytes for p in paths for v in load_file(str(p)).values())
        nparam=e*d+2*d*r+e*r*r
        assert stored== (nparam*(1+2/64) if name=="int8" else nparam*2)*L
        meta[name]=dict(stored_weight_bytes_per_virtual_rank=int(stored),stored_weight_bytes_8_ranks=int(8*stored),
             weight_files_total_bytes=sum(p.stat().st_size for p in paths),parameter_values=L*nparam,
             full_layer_sequential_parameter_read_bytes=int(stored//L),
             fp32_full_layer_coefficients_if_materialized_bytes=4*nparam,
             per_endpoint_macs_per_remote_message=2*d*r,
             per_endpoint_additional_macs_per_remote_expert_slot=d+r*r+r,
             per_home_projection_reuse_macs_saved_per_duplicate=r*d,
             group_bias_and_latent_accumulation_included=True)
    stats={}
    for l in range(L):
        w=weights(model,"shared32",l);rec=weights(model,"int8",l);q=load_file(str(weightpath(model,"int8",l)))
        for name in ["b","U","V","C"]:
            z=stats.setdefault(name,dict(sse=0.,source_sse=0.,scale_count=0,zero_scales=0,lost_nonzero_groups=0,max_absolute_error=0.))
            err=(w[name].float()-rec[name].float());sc=q[name+"_scale"]
            lost=(sc==0)&w[name].reshape(-1,64).ne(0).any(1)
            z["sse"]+=float(err.double().square().sum());z["source_sse"]+=float(w[name].double().square().sum())
            z["scale_count"]+=len(sc);z["zero_scales"]+=int((sc==0).sum());z["lost_nonzero_groups"]+=int(lost.sum())
            z["max_absolute_error"]=max(z["max_absolute_error"],float(err.abs().max()))
    for z in stats.values():z["relative_l2"]=(z["sse"]/z["source_sse"])**.5
    meta["int8"]["distortion"]=stats
    return meta
if __name__=="__main__":
    torch.set_num_threads(1)
    save(OUT/"verification.json",{m:dict(parity=compare(m),cost=cost(m)) for m in ("olmoe","granite")})
