"""Fit only when the frozen OLMoE transfer roles include a conditional decoder."""
from functools import lru_cache
from types import MethodType
from unittest.mock import patch
import torch
from granite_fit import capture
from granite_native import load
from granite_prepare import RESULT as OUT
from environment4 import read, runner, filehash
from study4 import fitted
from wire4 import encode4
from codec import decode,fromraw,unpacked,scale_decode,parts
from attribution_bias import accumulate

@lru_cache(maxsize=2)
def table(path=None,skew=False):
    d=torch.load(OUT/"conditional.pt",weights_only=True)
    return d["skew" if skew else "code"]

@torch.inference_mode()
def ensure():
    path=OUT/"conditional.pt";tag=filehash(OUT/"fit_inputs.json")
    if path.exists():
        assert torch.load(path,weights_only=True)["fit_inputs_sha256"]==tag
        return
    model=load();core=model.model
    docs=read(OUT/"fit_inputs.json")["docs"]
    b=runner.Batch(model,docs,OUT);x=core.embed_tokens(b.ids)*core.embedding_multiplier
    pos=torch.arange(x.shape[1]);kw=dict(attention_mask=core._update_causal_mask(None,x[:1],pos,None,False),
       position_ids=pos[None],use_cache=False,cache_position=pos,position_embeddings=core.rotary_emb(x[:1],pos[None]))
    sums={k:torch.zeros(24,2,n,dtype=torch.float64) for k,n in (("code",4),("skew",16))}
    for l,layer in enumerate(core.layers):
        block=layer.block_sparse_moe
        for i in range(0,len(docs),4):
            keep=b.mask[i:i+4].flatten()
            def collect(_,h):
                out,logits,t=capture(block,h,keep)
                ids=t["experts"].long();width=h.shape[-1]
                absolute=torch.where(keep)[0]
                keys,inv=(torch.arange(len(ids))[:,None]*8+ids//4).flatten().unique(sorted=True,return_inverse=True)
                v=torch.zeros(len(keys),width).index_add_(0,inv,(t["raw"]*t["gates"][:,:,None]).float().flatten(0,1)).bfloat16().float()
                pick=torch.where(absolute[keys//8]%8!=keys%8)[0]
                for loc in pick.split(96):
                    rows=absolute[keys[loc]//8];send=keys[loc]%8;y=v[loc]
                    packet=encode4(y,fitted,rows,send,l);pbytes=parts(fitted,width)[0];ng=width//32
                    meta=packet[:,16+pbytes:]
                    c=torch.from_numpy(unpacked(packet[:,16:16+pbytes],2)).long().view(len(loc),ng,32)
                    s=scale_decode(meta,"f16",ng);intercept=fromraw(meta[:,2*ng:],torch.float16).unsqueeze(-1)
                    skew=torch.bucketize((intercept/s.clamp_min(1e-30)).contiguous(),torch.tensor([-2.5,-1.5,-.5]))
                    error=(decode(packet,fitted,width)-y).reshape_as(c)
                    accumulate(sums["code"][l],c,s,error)
                    accumulate(sums["skew"][l],c+4*skew,s,error)
                return out,logits
            with patch.object(block,"forward",MethodType(collect,block)):
                x[i:i+4]=layer(x[i:i+4],**kw)[0]
    d={k:(a[:,0]/a[:,1].clamp_min(1e-30)).half() for k,a in sums.items()}
    tmp=path.with_suffix(".tmp");torch.save(dict(**d,fit_inputs_sha256=tag),tmp);tmp.replace(path)
