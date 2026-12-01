"""Fixed-message causal interventions and signed error strata on independent dev articles."""
from collections import defaultdict
from time import perf_counter
import json
import numpy as np
import torch
from attribution import HERE
from attribution_bias import ARMS,OUT,SPLITS,TRACE,H,groups,encode_info
from codec import rotate
from common import filehash,save
from method import Store

BINS={"channel":2048,"code":4,"scale_log2":12,"anchor":10,"layer":16,
      "single_expert_or_mixed":65,"sender":8,"experts_in_group":9,"message_rms_log2":12}
LOG2=np.array([-16,-14,-12,-10,-8,-6,-4,-2,0,2,4])
ANCHOR=np.array([-.1,-.03,-.01,-.003,0.,.003,.01,.03,.1])
REL=np.array([-4,-2,-1,-.5,-.25,-.1,-.025,0,.025,.1,.25,.5,1,2,4])
ABS=np.array([-.1,-.03,-.01,-.003,-.001,-.0003,-.0001,0,.0001,.0003,.001,.003,.01,.03,.1])
def histogram(store,kind,idx,err,norm,valid):
    b=BINS[kind]
    def count(v,weights=None,length=b):
        return np.bincount(v,weights=weights,minlength=length)
    def hist(v,edges,names,mask):
        row=idx[mask];bins=np.searchsorted(edges,v[mask],side="right");n=len(edges)+1
        store[kind+"/"+names]+=count(row*n+bins,length=b*n).reshape(b,n)
    moments=store[kind+"/moments"]
    for i,v in enumerate((None,err,abs(err),err**2,valid.astype(float),norm,abs(norm),norm**2,
                          (err<0).astype(float),(err==0).astype(float))):
        moments[:,i]+=count(idx,v)
    hist(err,ABS,"raw_hist",np.ones(len(err),dtype=bool));hist(norm,REL,"norm_hist",valid)

def signed_cells(name,store,y,c,s,anchor,ew,rows,send,expert,arity,layer):
    n=len(y);a=ARMS[name]
    # One channel from each 64-wide stratum; original flattened row and sender
    # cycle residues independently of expert contribution or quantization error.
    ch=((rows*17+send*23+layer*29)%64)[:,None]+torch.arange(0,H,64)[None]
    gr=ch//a.group
    er=ew.flatten(1).gather(1,ch).double().numpy().ravel()
    scale=s.squeeze(-1).gather(1,gr).double().numpy().ravel()
    norm=np.divide(er,scale,out=np.zeros_like(er),where=scale>0)
    an=anchor.squeeze(-1).gather(1,gr).double().numpy().ravel()
    rms=y.square().mean(1).sqrt().double().numpy()
    def replicate(x):return np.repeat(np.asarray(x),H//64)
    categories=dict(channel=ch.numpy().ravel(),code=c.flatten(1).gather(1,ch).numpy().ravel(),
       scale_log2=np.searchsorted(LOG2,np.log2(np.maximum(scale,1e-100))),
       anchor=np.searchsorted(ANCHOR,an),layer=np.full(len(er),layer),
       single_expert_or_mixed=replicate(expert.numpy()),sender=replicate(send.numpy()),
       experts_in_group=replicate(arity.numpy()),message_rms_log2=replicate(np.searchsorted(LOG2,np.log2(np.maximum(rms,1e-100)))))
    for k,idx in categories.items():histogram(store,k,idx,er,norm,scale>0)

def correction(name,table,layer,codes,scales,ob):
    index=codes+4*ob if table.shape[1]==16 else codes
    return rotate((scales*table[layer].float()[index]).flatten(1),ARMS[name].rot,True)

@torch.inference_mode()
def evaluate():
    torch.set_num_threads(1);t0=perf_counter()
    tab=torch.load(OUT/"decoder.pt",weights_only=True)
    assert tab["fit_sha256"]==filehash(SPLITS/"fit.json")
    fit={i["cluster"] for i in json.loads((SPLITS/"fit.json").read_text())["items"]}
    dev=json.loads((SPLITS/"dev.json").read_text())["items"]
    assert fit.isdisjoint(i["cluster"] for i in dev)
    fields=("source_sse","direct_sse","sum_error_sse","messages","coords","token_coords")
    total={};by_layer={};strata={}
    for n in ARMS:
        tables={}
        for k,b in BINS.items():
            tables[k+"/moments"]=np.zeros((b,10))
            tables[k+"/raw_hist"]=np.zeros((b,len(ABS)+1),np.int64)
            tables[k+"/norm_hist"]=np.zeros((b,len(REL)+1),np.int64)
        strata[n]=tables
    tracked={};prev=None
    for batch,l,y,rows,send,_,expert,arity,docs in groups("dev"):
        if batch!=prev:
            assert l==0
            stores={}; cumulative={};prev=batch
            items=json.loads((TRACE/"dev"/batch/"manifest.json").read_text())["spec"]["items"]
            nslots=len(items)*int(np.ceil(max(len(r["ids"]) for r in items)/8))*8
            sampled_positions=sum(min(24,len(r["ids"])) for r in items)
        k=rows*8+send
        for name in ARMS:
            q,c,s,anchor,ob,ew=encode_info(name,y,rows,send,l)
            # Used only in statistical strata; the decoder never receives expert labels.
            signed_cells(name,strata[name],y,c,s,anchor,ew,rows,send,expert,arity,l)
            table=tab["all_coefficients"][name]
            adj=correction(name,table,l,c,s,ob)
            outcomes={"plain":q,"conditional":q+adj,"opposite":q-adj,
                      "permuted":q+correction(name,table.roll(1,1),l,c,s,ob),
                      "conditional_offset":q+correction(name,tab["conditional_offset"][name],l,c,s,ob)}
            for mode in ("cr","conditional_cr","conditional_offset_cr","echo"):
                entry=(name,mode)
                if entry not in stores:
                    stores[entry]=[Store("q8",nslots,8,H) for _ in range(2 if mode=="echo" else 1)]
                banks=stores[entry];old=[st.get(k) for st in banks]
                feedback=.35*old[0]+.65*old[1] if mode=="echo" else old[0]
                u=y+.75*feedback
                nq,nc,ns,_,no,_=encode_info(name,u,rows,send,l)
                if mode in ("conditional_cr","conditional_offset_cr"):
                    weights=table if mode=="conditional_cr" else tab["conditional_offset"][name]
                    nq=nq+correction(name,weights,l,nc,ns,no)
                residual=u-nq
                for bank,current,beta in zip(banks,old,(.7,.3) if mode=="echo" else (0.,)):
                    bank.put(k,beta*current+(1-beta)*residual if beta else residual)
                outcomes[mode]=nq
            for label,pred in outcomes.items():
                key=name+"/"+label
                if key not in total:
                    total[key]=np.zeros(len(fields));by_layer[key]=np.zeros((16,2))
                if key not in cumulative:
                    cumulative[key]=torch.zeros(nslots,H,dtype=torch.float64)
                diff=(pred-y).double()
                per=diff.square().sum(1)
                e=float(per.sum());source_e=float(y.double().square().sum())
                np.add.at(by_layer[key],l,[source_e,e])
                total[key]+=[source_e,e,0,len(y),y.numel(),0]
                cumulative[key].index_add_(0,rows,diff)
                docscores=torch.zeros(len(dev),dtype=torch.float64).index_add_(0,docs,per)
                source_doc=torch.zeros(len(dev),dtype=torch.float64).index_add_(0,docs,y.double().square().sum(1))
                if (batch,key) not in tracked:tracked[batch,key]=np.zeros((len(dev),2))
                tracked[batch,key][:,0]+=source_doc.numpy()
                tracked[batch,key][:,1]+=docscores.numpy()
                if l==15:
                    total[key][2]+=float(cumulative[key].square().sum())
                    total[key][5]+=sampled_positions*H
        print(batch,l,len(y),round(perf_counter()-t0,1),flush=True)
    aggregated={}
    for k,raw in total.items():
        e=dict(zip(fields,raw.tolist()))
        e.update(relative_sse=e["direct_sse"]/e["source_sse"],sum_rms=(e["sum_error_sse"]/e["token_coords"])**.5)
        e["layer_source_and_direct_sse"]=by_layer[k].tolist()
        e["by_capture_batch_and_doc"]={b:v.tolist() for (b,m),v in tracked.items() if k==m}
        aggregated[k]=e
    np.savez_compressed(OUT/"signed_strata.npz",**{n+"/"+k:v for n,d in strata.items() for k,v in d.items()})
    bias={}
    for n,d in strata.items():
        stats={}
        for k in BINS:
            m=d[k+"/moments"];obs=m[:,0]>0
            charge=((m[obs,1]**2)/m[obs,0]).sum()/m[obs,3].sum()
            observed=m[:,4]>0
            normbias=((m[observed,5]**2)/m[observed,4]).sum()/m[observed,7].sum()
            stats[k]=dict(raw_conditional_squared_mean_fraction=charge,norm_conditional_squared_mean_fraction=normbias)
        bias[n]=stats
    save(OUT/"bias_trace.json",dict(dev_sha256=filehash(SPLITS/"dev.json"),training_sha256=tab["fit_sha256"],
        table_sha256=filehash(OUT/"decoder.pt"),calibration_seconds=tab["calibration_seconds"],analysis_seconds=perf_counter()-t0,
        measures=aggregated,observed_bias=bias,stratum_schema=dict(moments=["count","sum_error","sum_abs_error","sse","valid_norm_count",
        "sum_norm_error","sum_abs_norm_error","norm_sse","negative_count","exact_count"],raw_hist_edges=ABS.tolist(),norm_hist_edges=REL.tolist(),
        scale_and_magnitude_log2_edges=LOG2.tolist(),anchor_edges=ANCHOR.tolist(),bins=BINS)))
