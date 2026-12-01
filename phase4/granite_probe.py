"""Fixed unquantized return-trajectory test of checkpoint-specific predictors on separate articles."""
from time import perf_counter
from types import MethodType
from unittest.mock import patch
import torch
from transformers import AutoTokenizer
from environment4 import RESULT, read, filehash, runner, save
from granite_fit import capture,weights
from granite_native import load
from granite_prepare import CACHE,RESULT as OUT
from prediction_api import endpoints
import prediction_api
from study4 import fitted
from wire4 import encode4,decode4

@torch.inference_mode()
def main():
    if not (OUT/"fit.json").exists():raise ValueError("Finish fitting first")
    docs=read(RESULT/"dev.json")["items"]
    train=set(i["cluster"] for i in read(OUT/"fit_inputs.json")["docs"])
    assert train.isdisjoint(i["cluster"] for i in docs)
    tok=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)
    docs=[dict(id=x["id"],cluster=x["cluster"],ids=tok(x["text"],add_special_tokens=False)["input_ids"]) for x in docs]
    model=load();b=runner.Batch(model,docs,OUT);core=model.model
    x=core.embed_tokens(b.ids)*core.embedding_multiplier;pos=torch.arange(x.shape[1])
    kw=dict(attention_mask=core._update_causal_mask(None,x,pos,None,False),position_ids=pos[None],
            use_cache=False,cache_position=pos,position_embeddings=core.rotary_emb(x,pos[None]))
    records=[];t0=perf_counter()
    for l,layer in enumerate(core.layers):
        block=layer.block_sparse_moe
        def test(_,h):
            valid=torch.where(b.mask.flatten())[0]
            out,logits,t=capture(block,h,b.mask.flatten())
            ids=t["experts"].long();g=t["gates"];d=out.shape[-1]
            keys,inv=(torch.arange(len(ids))[:,None]*8+ids//4).flatten().unique(sorted=True,return_inverse=True)
            grouped=torch.zeros(len(keys),d).index_add_(0,inv,(t["raw"]*g[:,:,None]).float().flatten(0,1)).bfloat16().float()
            remote=(valid[keys//8]%8!=keys%8)
            k=keys[remote];rows=k//8;send=k%8;y=grouped[remote]
            # Dispatch API takes flattened padded row numbers; scatter compact real positions back into the batch.
            hfull=h.flatten(0,1);efull=torch.zeros(len(hfull),8,dtype=torch.long)
            wfull=torch.zeros(len(hfull),8,dtype=torch.bfloat16)
            efull[valid]=ids;wfull[valid]=g;absolute=valid[rows]
            def mse(v):return v.double().square().sum(-1)
            bydoc=absolute//b.ids.shape[1]
            def aggregate(v):return torch.zeros(len(docs),dtype=torch.float64).index_add_(0,bydoc,v.double()).tolist()
            def quant(v):
                z=[]
                for start in range(0,len(k),96):
                    sl=slice(start,start+96)
                    buf=encode4(v[sl],fitted,absolute[sl],send[sl],l)
                    z.append(decode4(buf,fitted,d,l))
                return torch.cat(z)
            base=mse(y-quant(y))
            row=dict(layer=l,energy=aggregate(mse(y)),centered=aggregate(mse(y-y.mean(0))),
                     ordinary=aggregate(base),counts=aggregate(torch.ones(len(k))),features=d)
            for name in ("mean","shared32"):
                with patch.object(prediction_api,"weights",weights):
                    sender,owner=endpoints(name,l,hfull,wfull,efull,absolute*8+send,8,32)
                assert torch.equal(sender,owner)
                diff=y-sender
                row[name]=dict(residual=aggregate(mse(diff)),coded=aggregate(mse(y-(owner+quant(diff)))),
                               endpoint_max_abs=float((sender-owner).abs().max()))
            records.append(row)
            return out,logits
        with patch.object(block,"forward",MethodType(test,block)):
            x=layer(x,**kw)[0]
    result={}
    for name in ("mean","shared32"):
        total=lambda k:sum(sum(r[k]) for r in records)
        pred=lambda k:sum(sum(r[name][k]) for r in records)
        result[name]=dict(grouped_sse_ratio=pred("coded")/total("ordinary"),
                centered_r2=1-pred("residual")/total("centered"),
                uncentered_relative_energy=pred("residual")/total("energy"),
                absolute_residual_rms=(pred("residual")/(1024*total("counts")))**.5,
                articles_improved=sum(sum(r[name]["coded"][j] for r in records)<sum(r["ordinary"][j] for r in records) for j in range(len(docs))))
    save(OUT/"probe.json",dict(fit_sha256=filehash(OUT/"fit.json"),dev_sha256=filehash(RESULT/"dev.json"),elapsed_s=perf_counter()-t0,
             docs=docs,layers=records,metrics=result,scope="Fixed grouped-BF16 trajectory on separate development docs, no quality-based transfer tuning"))
    print(result,flush=True)
if __name__=="__main__":main()
