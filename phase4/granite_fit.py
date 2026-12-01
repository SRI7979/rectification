"""Granite-specific expert-mean/shared32 calibration on fit documents only."""
import json
from functools import lru_cache
from time import perf_counter
from types import MethodType
from unittest.mock import patch
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer
from granite_native import load, actual_routing
from granite_prepare import CACHE, RESULT as OUT, REV
from environment4 import RESULT, HERE4, runner, read, save, locked, filehash
from prediction_fit import params, shared

@lru_cache(maxsize=48)
def weights(name,layer):
    if name not in ("mean","shared32"):raise ValueError(name)
    w=load_file(str(OUT/"models"/name/f"{layer:02d}.safetensors"))
    return dict(kind="mean" if name=="mean" else "shared",**w)

def capture(block,h,keep):
    b,n,width=h.shape
    flat=h.flatten(0,1)
    routed=block.router(flat)
    order,idx,gates,counts,logits=routed
    first,second=block.input_linear(flat[idx],counts).chunk(2,-1)
    raw=block.output_linear(block.activation(first)*second,counts)
    byslot=torch.empty_like(raw)
    byslot[order]=raw
    ids,w,_=actual_routing(routed)
    raw=byslot.view(len(flat),8,width)
    weighted=(raw*w[:,:,None]).float().flatten(0,1)
    rows=torch.arange(len(flat))
    keys=rows[:,None]*8+ids//4
    active,inv=keys.flatten().unique(sorted=True,return_inverse=True)
    groups=torch.zeros(len(active),width).index_add_(0,inv,weighted).bfloat16()
    combined=torch.zeros(len(flat),width).index_add_(0,active//8,groups.float()).bfloat16().view_as(h)
    pairs=dict(h=flat[keep],raw=raw[keep],experts=ids[keep].byte(),gates=w[keep])
    return combined,logits,pairs

@torch.inference_mode()
def main():
    assert read(OUT/"parity.json")["model"]==REV
    tok=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)
    inputs=read(RESULT/"fit.json")["items"]
    docs=[dict(id=x["id"],cluster=x["cluster"],ids=tok(x["text"],add_special_tokens=False)["input_ids"][:64]) for x in inputs]
    assert len(set(x["cluster"] for x in docs))==48
    locked(OUT/"fit_inputs.json",dict(source_sha256=filehash(RESULT/"fit.json"),docs=docs))
    marker=OUT/"fit.json"
    if marker.exists():
        evidence=read(marker)
        assert all(filehash(OUT/p)==h for p,h in evidence["weights"].items())
        return
    model=load();batch=runner.Batch(model,docs,OUT);core=model.model
    begin=perf_counter();x=core.embed_tokens(batch.ids)*core.embedding_multiplier
    pos=torch.arange(x.shape[1]);kw=dict(attention_mask=core._update_causal_mask(None,x[:1],pos,None,False),
                  position_ids=pos[None],use_cache=False,cache_position=pos,
                  position_embeddings=core.rotary_emb(x[:1],pos[None]))
    records=[]; hashes={}; times={}
    for li,layer in enumerate(core.layers):
        parts=[];t0=perf_counter()
        for j in range(0,len(docs),4):
            keep=batch.mask[j:j+4].flatten()
            def traced(block,h):
                out,logits,data=capture(block,h,keep)
                parts.append(data)
                return out,logits
            block=layer.block_sparse_moe
            with patch.object(block,"forward",MethodType(traced,block)):
                x[j:j+4]=layer(x[j:j+4],**kw)[0]
        t={k:torch.cat([r[k] for r in parts]) for k in parts[0]};del parts
        start=perf_counter();f=params(t,nexperts=32)
        packs={"mean":{"b":f[5].bfloat16().contiguous()},"shared32":shared(t,f,32,False,li,nexperts=32)}
        times[li]=dict(capture_s=start-t0,fit_s=perf_counter()-start)
        for name,w in packs.items():
            path=OUT/"models"/name/f"{li:02d}.safetensors";path.parent.mkdir(parents=True,exist_ok=True)
            tensors={k:v for k,v in w.items() if torch.is_tensor(v)}
            if path.exists():
                old=load_file(str(path))
                assert all(torch.equal(old[k],v) for k,v in tensors.items())
            else:
                temp=path.with_suffix(".tmp");save_file(tensors,str(temp));temp.replace(path)
            hashes[str(path.relative_to(OUT))]=filehash(path)
        records.append(dict(layer=li,positions=len(t["h"]),expert_counts=torch.bincount(t["experts"].long().flatten(),minlength=32).tolist()))
        print("fit",li,round(perf_counter()-t0,1),flush=True)
        del t,f,packs
    save(marker,dict(revision=REV,fit_inputs_sha256=filehash(OUT/"fit_inputs.json"),
                     elapsed_s=perf_counter()-begin,weights=hashes,times=times,counts=records,
                     parameters={"mean":24*32*1024,"shared32":24*(2*1024*32+32*32*32+32*1024)},
                     source="Grouped unquantized BF16 layer trajectory, 48 independent fit articles; exact Phase 4 estimators."))
if __name__=="__main__":main()
