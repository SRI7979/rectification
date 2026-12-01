"""Fit reduced-rank predictors and physically quantize the archived parameters."""
from time import perf_counter
from types import MethodType
from unittest.mock import patch
import argparse
import torch
from safetensors.torch import load_file,save_file
from base import OUT,CACHE,P4,read,save,filehash
from prediction_fit import load as load_pairs, params,shared

def stash(path,pack):
    path.parent.mkdir(parents=True,exist_ok=True)
    tensors={k:v.contiguous() for k,v in pack.items() if isinstance(v,torch.Tensor)}
    if path.exists():
        old=load_file(str(path));assert set(old)==set(tensors) and all(torch.equal(old[k],v) for k,v in tensors.items())
    else:
        temp=path.with_suffix(".tmp");save_file(tensors,str(temp));temp.replace(path)
def weightpath(model,name,l):
    if name in ("mean","shared32") or (model=="olmoe" and name=="shared8"):
        return P4/("prediction_results" if model=="olmoe" else "granite_results")/"models"/name/f"{l:02}.safetensors"
    return OUT/"weights"/model/name/f"{l:02}.safetensors"
def fitlayer(model,l,t):
    n=64 if model=="olmoe" else 32
    out={}
    if t is not None:
        start=perf_counter();f=params(t,nexperts=n)
        for rank in ([16] if model=="olmoe" else [8,16]):
            w=shared(t,f,rank,False,l,nexperts=n);stash(weightpath(model,f"shared{rank}",l),w)
        out["ridge_seconds"]=perf_counter()-start
    source=weightpath(model,"shared32",l);w=load_file(str(source));q={}
    for k,v in w.items():
        a=v.float().reshape(-1,64)
        s=(a.abs().amax(1)/127).half()
        q[k+"_scale"]=s
        q[k+"_code"]=(a/s.float().clamp_min(1e-30)[:,None]).round().clamp(-127,127).to(torch.int8).reshape_as(v)
    stash(weightpath(model,"int8",l),q)
    return out|{"source_sha256":filehash(source),"bytes":{name:sum(v.nbytes for v in load_file(str(weightpath(model,name,l))).values()) for name in ("shared8","shared16","shared32","int8","mean")}}
def thin(t):
    i=torch.arange(len(t["h"]));sel=i%4==0
    return {k:v[sel].contiguous() for k,v in t.items()}
@torch.inference_mode()
def main(model):
    torch.set_num_threads(2)
    if model=="olmoe":
        results=[]
        for l in range(16):
            t=load_pairs("fit",l);results.append(fitlayer(model,l,t))
            stash(CACHE/model/"fit"/f"{l:02}.safetensors",thin(t));del t
            print(model,l,flush=True)
    else:
        from granite_native import load
        from granite_prepare import CACHE as MC
        from granite_fit import capture
        from environment4 import runner
        from transformers import AutoTokenizer
        modelobj=load();tok=AutoTokenizer.from_pretrained(MC,local_files_only=True)
        results=[]
        for split in ("fit","dev"):
            docs=read(P4/"results"/f"{split}.json")["items"]
            items=[dict(id=d["id"],cluster=d["cluster"],ids=tok(d["text"],add_special_tokens=False)["input_ids"][:64] if split=="fit" else tok(d["text"],add_special_tokens=False)["input_ids"]) for d in docs]
            batch=runner.Batch(modelobj,items,OUT);core=modelobj.model
            x=core.embed_tokens(batch.ids)*core.embedding_multiplier;pos=torch.arange(x.shape[1])
            kw=dict(attention_mask=core._update_causal_mask(None,x[:1],pos,None,False),position_ids=pos[None],use_cache=False,
                    cache_position=pos,position_embeddings=core.rotary_emb(x[:1],pos[None]))
            for l,layer in enumerate(core.layers):
                parts=[]
                for j in range(0,len(items),4):
                    keep=batch.mask[j:j+4].flatten()
                    def traced(block,h):
                        y,logits,p=capture(block,h,keep)
                        rows=torch.where(keep)[0]+j*batch.ids.shape[1]
                        p.update(rows=rows,document=rows//batch.ids.shape[1]);parts.append(p)
                        return y,logits
                    block=layer.block_sparse_moe
                    with patch.object(block,"forward",MethodType(traced,block)):
                        x[j:j+4]=layer(x[j:j+4],**kw)[0]
                t={k:torch.cat([p[k] for p in parts]) for k in parts[0]}
                if split=="fit":results.append(fitlayer(model,l,t))
                stash(CACHE/model/split/f"{l:02}.safetensors",thin(t) if split=="fit" else t)
                del parts,t
                print(model,split,l,flush=True)
    hashes={k:[filehash(weightpath(model,k,l)) for l in range(len(results))] for k in ("shared8","shared16","shared32","int8","mean")}
    save(OUT/(model+"_fit.json"),dict(weights=hashes,layers=results,fit_articles=filehash(P4/"results/fit.json")))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=["granite","olmoe"]);main(p.parse_args().model)
