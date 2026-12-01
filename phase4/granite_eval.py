"""Secondary architecture transfer. Read only sealed structures and phase-specific data."""
import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import torch
import numpy as np
from transformers import AutoTokenizer
from granite_native import actual_routing, forward, load, slots
from granite_prepare import CACHE, RESULT as OUT, REV
from environment4 import HERE4, RESULT, P3, filehash, read, locked, save, runner
from live4 import State4
from study4 import native, grouped, fitted, rotated, cr, dual
from wire4 import Arm4
from granite_fit import weights as granite_weights
import prediction_api
import attribution
from granite_lut import ensure as ensure_lut, table as granite_table

def manifest():
    p=RESULT/"freeze.json"
    audit=read(RESULT/"split_audit.json")
    assert audit["freeze_sha256"]==filehash(p) and audit["sha256"]["confirm"]==filehash(RESULT/"confirm.json")
    roles={k:Arm4(**a) for k,a in read(p)["roles"].items() if k!="wide_three_bit"}
    roles.update(fitted=fitted,fitted_echo=dual(fitted))
    inputs=read(RESULT/"confirm.json")["items"][:32]
    assert len(inputs)==32 and len({x["cluster"] for x in inputs})==32
    used=set()
    for stage in ("fit","dev","select"):
        used.update(x["cluster"] for x in read(RESULT/(stage+".json"))["items"])
    assert not used.intersection(x["cluster"] for x in inputs)
    tok=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)
    docs=[dict(id=x["id"],cluster=x["cluster"],text_sha256=hashlib.sha256(x["text"].encode()).hexdigest(),
               ids=tok(x["text"],add_special_tokens=False)["input_ids"]) for x in inputs]
    plan=dict(revision=REV,upstream_freeze_sha256=filehash(p),split_audit_sha256=filehash(RESULT/"split_audit.json"),confirm_sha256=filehash(RESULT/"confirm.json"),
              checkpoint_sha256=filehash(OUT/"checkpoint.json"),parity_sha256=filehash(OUT/"parity.json"),canonical_sha256=filehash(OUT/"canonical.json"),
              protocol_sha256=filehash(HERE4/"granite_protocol.md"),docs=docs,
              codebooks_sha256=filehash(P3/"results/calibrated.json"),roles={k:asdict(a) for k,a in roles.items()},
              analysis="Exploratory transfer, first 32 documents; no Granite hyperparameter tuning")
    plan["source_sha256"]={n:filehash(HERE4/n) for n in ("granite_eval.py","granite_native.py","granite_fit.py","granite_lut.py","granite_report.py","live4.py","wire4.py","prediction.py","prediction_fit.py","prediction_api.py")}
    if any(a.prediction for a in roles.values()):
        fit=read(OUT/"fit.json")
        assert fit["fit_inputs_sha256"]==filehash(OUT/"fit_inputs.json")
        assert all(filehash(OUT/k)==v for k,v in fit["weights"].items())
        plan["calibration_sha256"]=filehash(OUT/"fit.json")
    if any(a.mean for a in roles.values()):
        ensure_lut()
        plan["conditional_decoder_sha256"]=filehash(OUT/"conditional.pt")
    locked(OUT/"transfer_plan.json",plan)
    return docs,roles

def adapter(state):
    def run(block,h):
        order,index,gates,counts,logits,y=slots(block,h)
        ids,w,_=actual_routing((order,index,gates,counts,logits))
        assert len(counts)%state.ranks==0
        state.record(w,ids)
        if state.arm.prediction:state.h=h.flatten(0,1)
        per_slot=torch.empty_like(y)
        per_slot[order]=y
        combine=state.combine(per_slot.view(len(logits),ids.shape[-1],h.shape[-1]),ids,len(counts))
        return combine.view_as(h),logits
    return run

def metrics(batch,ref,ref_routes,logits,trace,state):
    routes=torch.stack([t[0].to(torch.uint8) for t in trace]).reshape_as(ref_routes)
    assert torch.equal(routes[0][batch.mask],ref_routes[0][batch.mask])
    d=[]
    for j,x in enumerate(batch.items):
        n=len(x["ids"]);y=logits[j,:n-1].float();target=batch.ids[j,1:n]
        nll=torch.nn.functional.cross_entropy(y.double(),target,reduction="sum")
        diff=y.double()-ref[j,:n-1].double()
        ids=routes[:,j,:n].sort(-1).values; baseline=ref_routes[:,j,:n].sort(-1).values
        miss=~(ids.unsqueeze(-1)==baseline.unsqueeze(-2)).any(-1)
        sums={k:sum(float(layer[k][j]) for layer in state.layers) for k in state.layers[0]} if state and state.layers else {}
        max_temp=max((layer["packing_scratch_peak_bytes"][j].item() for layer in state.layers),default=0) if state else 0
        d.append(dict(id=x["id"],cluster=x["cluster"],tokens=n-1,nll_sum=nll.item(),
               correct=int((y.argmax(-1)==target).sum()),logit_sse=diff.square().sum().item(),n_logits=diff.numel(),
               max_logit=float(diff.abs().max()),changed=int(miss.any(-1).sum()),route_total=ids.shape[0]*n,
               missing_experts=int(miss.sum()),layer_changed=miss.any(-1).sum(-1).tolist(),cost=sums,
               cap_repack_peak_bytes=max_temp))
    return d

@torch.inference_mode()
def evaluate(model,docs,arms,dest):
    batch=runner.Batch(model,docs,dest);t=perf_counter();ref,trace=forward(model,batch.ids)
    wall=perf_counter()-t
    rt=torch.stack([a[0].to(torch.uint8) for a in trace]).reshape(24,*batch.ids.shape,8)
    for a in arms:
        out=dest/(a.key+".json")
        tracename=dest/"routes"/(a.key+".npz")
        if out.exists():
            r=read(out)
            assert r["input_sha256"]==batch.tag and r["arm"]==asdict(a)
            if dest.parent.name=="transfer":assert filehash(tracename)==r["trace_sha256"]
            continue
        state=None
        if a.method=="native": y,ts,seconds=ref,trace,wall
        else:
            state=State4(a,batch.mask);t=perf_counter()
            y,ts=forward(model,batch.ids,adapter(state));seconds=perf_counter()-t
            assert all(torch.equal(state.ids[l],ts[l][0].to(torch.uint8)) for l in range(24))
        records=metrics(batch,ref,rt,y,ts,state)
        trace_hash=None
        if dest.parent.name=="transfer":
            tracename.parent.mkdir(exist_ok=True,parents=True)
            arrays=dict(mask=batch.mask.numpy(),ids=torch.stack([v[0].byte() for v in ts]).reshape(24,*batch.ids.shape,8).numpy())
            if a.method=="native":
                arrays["gate_bf16"]=torch.stack([v[1] for v in ts]).reshape_as(rt).contiguous().view(torch.uint16).numpy()
            tmp=tracename.with_suffix(".tmp")
            with tmp.open("wb") as f:np.savez_compressed(f,**arrays)
            tmp.replace(tracename);trace_hash=filehash(tracename)
        save(out,dict(arm=asdict(a),input_sha256=batch.tag,items=records,active_host_seconds=seconds,trace_sha256=trace_hash,
                      store_seconds=state.store_seconds if state else 0,
                      state_bytes=state.state_bytes if state else 0,padded_positions=batch.ids.numel(),
                      real_positions=int(batch.mask.sum())))
        print(dest.name,a.key,round(seconds,2),flush=True)
        del state,y,ts

def main(smoke):
    assert read(OUT/"parity.json")["model"]==REV
    if smoke:
        tok=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)
        x=read(RESULT/"dev.json")["items"][0]
        docs=[dict(id=x["id"]+"-granite-smoke",cluster=x["cluster"],
                   ids=tok(x["text"],add_special_tokens=False)["input_ids"][:12])]
        arms=[native,grouped,fitted,cr(fitted),dual(fitted),rotated,replace(fitted,prediction="mean"),replace(fitted,prediction="shared32")]
        dest=OUT/"smoke"
    else:
        docs,roles=manifest()
        arms=list(dict.fromkeys([native,*roles.values()]))
        dest=OUT/"transfer"
    model=load()
    chunk=8
    with patch.object(prediction_api,"weights",granite_weights),patch.object(attribution,"load_table",granite_table):
        for j in range(0,len(docs),chunk):
            evaluate(model,docs[j:j+chunk],arms,dest/("batch%02d"%(j//chunk)))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    main(parser.parse_args().smoke)
