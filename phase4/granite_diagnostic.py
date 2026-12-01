"""Exploratory post-transfer diagnostic. Reads only Granite fit weights and development passages."""
from dataclasses import asdict,replace
from time import perf_counter
from unittest.mock import patch
import json
import numpy as np
import torch
from transformers import AutoTokenizer
from environment4 import RESULT as SPLITS,runner,read,save,locked,filehash
from granite_prepare import RESULT,CACHE
from granite_native import load,forward
from granite_eval import adapter,metrics
from granite_fit import weights
from study4 import fitted,native,cr,dual
from live4 import State4
import live4,prediction_api
from codec import unpacked
from wire4 import decode4,encode4
OUT=RESULT/"posthoc_dev"
ROLES={"native":native,"plain":fitted,"dual":dual(fitted),"mean":replace(fitted,prediction="mean"),
       "mean_cr":replace(cr(fitted),prediction="mean"),"mean_dual":replace(dual(fitted),prediction="mean"),
       "shared":replace(fitted,prediction="shared32")}
ENDPOINTS=prediction_api.endpoints

class ProbeState(State4):
    def __init__(self,a,mask):
        super().__init__(a,mask)
        self.diagnostics=[]
    def combine(self,values,ids,nexperts):
        width=values.shape[-1];tok=torch.where(self.mask.flatten())[0];sender=ids[tok].long()//4
        keys,inv=(tok[:,None]*8+sender).flatten().unique(sorted=True,return_inverse=True)
        y=torch.zeros(len(keys),width).index_add_(0,inv,values[tok].flatten(0,1).float()).bfloat16().float()
        remote=keys%8!=keys//8%8
        self.keys=keys[remote];self.y=y[remote];self.p=torch.zeros_like(self.y)
        rms=self.y.square().mean(1).sqrt()
        cuts=torch.quantile(rms,torch.tensor([.25,.5,.75]))
        self.bin=(rms[:,None]>cuts).sum(1);self.bybin=torch.zeros(4,6,dtype=torch.float64)
        self.stats=dict(layer=len(self.layers),rms_quartiles=cuts.tolist(),min_scale=float("inf"),max_scale=0.,
               max_abs_intercept=0.,groups=0,zero_scale=0,decoder_max_error=0.,mean_formula_max_error=0.,
               endpoint_max_error=0.,max_abs_quantizer_input=0.,zero_scale_nonconstant=0)
        with patch.object(prediction_api,"endpoints",self.end),patch.object(live4,"encode4",self.encode),patch.object(live4,"decode4",self.decode):
            result=super().combine(values,ids,nexperts)
        self.stats["magnitude_quartiles"]=self.bybin.tolist()
        self.diagnostics.append(self.stats)
        return result
    def end(self,name,layer,h,gates,ids,keys,ranks,nexperts):
        sender,home=ENDPOINTS(name,layer,h,gates,ids,keys,ranks,nexperts)
        assert torch.equal(keys,self.keys)
        self.stats["endpoint_max_error"]=(sender-home).abs().max().item();assert torch.equal(sender,home)
        if name=="mean":
            b=weights(name,layer)["b"].float()
            rows=keys//8;owners=keys%8
            manual=torch.zeros_like(sender)
            for slot in range(8):
                e=ids[rows,slot].long();ix=torch.where(e//4==owners)[0]
                manual[ix]+=b[e[ix]]*gates[rows[ix],slot,None].float()
            self.stats["mean_formula_max_error"]=(manual-sender).abs().max().item()
            assert torch.equal(manual,sender)
        self.p=sender
        return sender,home
    def encode(self,u,arm,rows,send,layer):
        wire=encode4(u,arm,rows,send,layer);self.ix=torch.searchsorted(self.keys,rows*8+send)
        assert torch.equal(self.keys[self.ix],rows*8+send)
        self.u=u
        assert torch.isfinite(u).all()
        self.stats["max_abs_quantizer_input"]=max(self.stats["max_abs_quantizer_input"],u.abs().max().item())
        return wire
    def decode(self,wire,arm,width,layer):
        q=decode4(wire,arm,width,layer);g=width//32
        # Independently parse serialized 2-bit payload and both little-endian FP16 parameters.
        scale=torch.from_numpy(wire[:,16+width//4:16+width//4+g*2].copy().view("<f2")).float()
        intercept=torch.from_numpy(wire[:,16+width//4+g*2:].copy().view("<f2")).float()
        codes=torch.from_numpy(unpacked(wire[:,16:16+width//4],2)).float().reshape(len(wire),g,32)
        manual=(codes*scale[:,:,None]+intercept[:,:,None]).flatten(1)
        assert torch.equal(manual,q) and torch.isfinite(q).all() and torch.isfinite(scale).all() and torch.isfinite(intercept).all()
        self.stats["decoder_max_error"]=max(self.stats["decoder_max_error"],(manual-q).abs().max().item())
        z=self.stats;z["min_scale"]=min(z["min_scale"],scale.min().item());z["max_scale"]=max(z["max_scale"],scale.max().item())
        z["max_abs_intercept"]=max(z["max_abs_intercept"],intercept.abs().max().item())
        z["groups"]+=scale.numel();z["zero_scale"]+=int((scale==0).sum())
        ug=self.u.reshape_as(codes)
        z["zero_scale_nonconstant"]+=int(((scale==0)&(ug.amin(-1)!=ug.amax(-1))).sum())
        ix=self.ix;y=self.y[ix];p=self.p[ix]
        mag=lambda a:a.double().square().sum(-1)
        src=mag(y);pred=mag(p);err=mag(p+q-y)
        cols=torch.stack((torch.ones_like(src),src,pred,mag(y-p),err,(pred>16*src).double()),-1)
        self.bybin.index_add_(0,self.bin[ix],cols)
        return q

@torch.inference_mode()
def main():
    OUT.mkdir(exist_ok=True);src=SPLITS/"dev.json"
    fit={r["cluster"] for r in read(RESULT/"fit_inputs.json")["docs"]}
    tokenizer=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)
    docs=[dict(id=x["id"],cluster=x["cluster"],ids=tokenizer(x["text"],add_special_tokens=False)["input_ids"]) for x in read(src)["items"]]
    assert len(docs)==12 and fit.isdisjoint(x["cluster"] for x in docs)
    locked(OUT/"plan.json",dict(scope="post-hoc development-only diagnostic; no algorithm or weight changes",
          dev_sha256=filehash(src),fit_sha256=filehash(RESULT/"fit.json"),docs=docs,
          roles={k:asdict(a) for k,a in ROLES.items()}))
    model=load();b=runner.Batch(model,docs,OUT);t0=perf_counter();ref,trace=forward(model,b.ids)
    rt=torch.stack([a[0].byte() for a in trace]).reshape(24,*b.ids.shape,8)
    assert torch.isfinite(ref).all()
    for role,a in ROLES.items():
        path=OUT/(role+".json")
        if path.exists():
            d=read(path);assert d["input_sha256"]==b.tag and d["arm"]==asdict(a)
            continue
        t=perf_counter();state=None
        if role=="native":y,ts=ref,trace
        else:
            state=ProbeState(a,b.mask)
            with patch.object(prediction_api,"weights",weights):y,ts=forward(model,b.ids,adapter(state))
            assert torch.isfinite(y).all()
            for hist in state.stores:
                assert torch.isfinite(hist.scales).all()
        r=metrics(b,ref,rt,y,ts,state)
        layerdata=[]
        if state:
            for z,m in zip(state.diagnostics,state.layers):
                z["totals"]={k:m[k].sum().item() for k in ("remote","direct_sse","source_sse","prediction_sse","eligible_sse",
                                  "correction_sse","written_sse","endpoint_disagreement_sse","encoded_bytes")}
                z["route_changed"]=sum(row["layer_changed"][z["layer"]] for row in r)
                z["direct_sse_recount_error"]=abs(sum(v[4] for v in z["magnitude_quartiles"])-z["totals"]["direct_sse"])
                assert z["direct_sse_recount_error"]<=1e-5*max(1,z["totals"]["direct_sse"])
                layerdata.append(z)
        save(path,dict(input_sha256=b.tag,arm=asdict(a),items=r,layers=layerdata,seconds=perf_counter()-t))
        print(role,round(perf_counter()-t,1),flush=True)
    print("finished",round(perf_counter()-t0,1),flush=True)
if __name__=="__main__":main()
