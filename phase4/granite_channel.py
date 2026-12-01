"""Fixed-trajectory follow-up on extreme predictor-mean coordinates, only on the dev split."""
from unittest.mock import patch
from types import MethodType
import torch
from environment4 import read,save,runner
from granite_prepare import RESULT
from granite_native import load
from granite_fit import weights,capture
from granite_diagnostic import OUT
from study4 import fitted
from wire4 import encode4,decode4
from prediction_api import endpoints
import prediction_api

@torch.inference_mode()
def main(quartiles=False):
    plan=read(OUT/"plan.json");docs=plan["docs"];model=load();core=model.model;b=runner.Batch(model,docs,OUT)
    x=core.embed_tokens(b.ids)*core.embedding_multiplier;pos=torch.arange(x.shape[1])
    kw=dict(attention_mask=core._update_causal_mask(None,x,pos,None,False),position_ids=pos[None],
            use_cache=False,cache_position=pos,position_embeddings=core.rotary_emb(x,pos[None]))
    # Select the two layers with the largest coordinate in the fit-only mean tensors.
    chosen={}
    for l in range(24):
        learned=weights("mean",l)["b"].float()
        i,j=divmod(int(learned.abs().argmax()),learned.shape[1])
        chosen[l]=dict(expert=i,channel=j,mean=learned[i,j].item(),
                fraction_mean_energy=learned[:,j].double().square().sum().item()/learned.double().square().sum().item())
    target=sorted(chosen,key=lambda l:-abs(chosen[l]["mean"]))[:2];records={}
    for l,layer in enumerate(core.layers):
        block=layer.block_sparse_moe
        def diagnosed(_,h):
            keep=b.mask.flatten();out,logits,t=capture(block,h,keep)
            if l not in target:return out,logits
            ids=t["experts"].long();g=t["gates"];width=h.shape[-1];valid=torch.where(keep)[0]
            full=h.flatten(0,1);eall=torch.zeros(len(full),8,dtype=torch.long);wall=torch.zeros(len(full),8,dtype=torch.bfloat16)
            eall[valid]=ids;wall[valid]=g
            keys,inv=(torch.arange(len(ids))[:,None]*8+ids//4).flatten().unique(sorted=True,return_inverse=True)
            y=torch.zeros(len(keys),width).index_add_(0,inv,(t["raw"]*g[:,:,None]).float().flatten(0,1)).bfloat16().float()
            remote=valid[keys//8]%8!=keys%8;y=y[remote];keys=keys[remote]
            rows=valid[keys//8];send=keys%8;config=chosen[l]
            exposed=(ids[keys//8]==config["expert"]).any(1)&(send==config["expert"]//4)
            dims=torch.arange(width);ch=config["channel"]
            regions={"extreme":dims==ch,"neighbors":(dims//32==ch//32)&(dims!=ch),"other_groups":dims//32!=ch//32}
            row=dict(**config,arms={},packets=len(y),exposed=int(exposed.sum()))
            partitions={"all":torch.ones(len(y),dtype=torch.bool),"expert_present":exposed,"expert_absent":~exposed}
            if quartiles:
                magnitude=y.float().square().mean(-1).sqrt()
                cuts=torch.quantile(magnitude,torch.tensor([.25,.5,.75]))
                bins=(magnitude[:,None]>cuts).sum(1)
                row["source_rms_cuts"]=cuts.tolist()
                for k in range(4):
                    partitions[f"quartile{k+1}"]=bins==k
                    partitions[f"quartile{k+1}_exposed"]=(bins==k)&exposed
            for role in ("plain","mean","shared32"):
                if role=="plain":p=torch.zeros_like(y)
                else:
                    with patch.object(prediction_api,"weights",weights):
                        p,r=endpoints(role,l,full,wall,eall,rows*8+send,8,32)
                    assert torch.equal(p,r)
                err=[]
                for start in range(0,len(y),96):
                    sl=slice(start,start+96);buf=encode4(y[sl]-p[sl],fitted,rows[sl],send[sl],l)
                    err.append((p[sl]+decode4(buf,fitted,width,l)-y[sl]).double())
                sq=torch.cat(err).square();en=y.double().square()
                row["arms"][role]={maskname:{reg:dict(sse=sq[m][:,v].sum().item(),energy=en[m][:,v].sum().item(),n=int(m.sum()*v.sum()))
                    for reg,v in regions.items()} for maskname,m in partitions.items()}
            records[l]=row
            return out,logits
        with patch.object(block,"forward",MethodType(diagnosed,block)):x=layer(x,**kw)[0]
    if quartiles:
        old=read(OUT/"channel.json")["layers"]
        for l,row in records.items():
            for k,sets in old[str(l)]["arms"].items():
                for key,value in sets.items():assert row["arms"][k][key]==value
    save(OUT/("channel_quartiles.json" if quartiles else "channel.json"),dict(scope="post-hoc, development grouped-BF16 trajectory only",selection="largest fit-only per-expert mean magnitude in two distinct layers",layers=records))
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--quartiles",action="store_true")
    main(parser.parse_args().quartiles)
