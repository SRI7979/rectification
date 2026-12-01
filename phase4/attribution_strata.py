"""Test reproducibility of marginal signed biases using independent fit documents."""
import numpy as np
import torch
from attribution_bias import ARMS,OUT,groups,encode_info
from attribution_eval import BINS,ABS,REL,signed_cells
from common import read,save

@torch.inference_mode()
def run():
    torch.set_num_threads(1)
    train={}
    for n in ARMS:
        train[n]={}
        for field,k in BINS.items():
            for suffix,ncols in (("moments",10),("raw_hist",len(ABS)+1),("norm_hist",len(REL)+1)):
                train[n][field+"/"+suffix]=np.zeros((k,ncols),dtype=float if suffix=="moments" else np.int64)
    for _,l,y,rows,sender,_,ex,arity,_ in groups("fit"):
        for n in ARMS:
            _,c,s,a,bins,err=encode_info(n,y,rows,sender,l)
            signed_cells(n,train[n],y,c,s,a,err,rows,sender,ex,arity,l)
    held=np.load(OUT/"signed_strata.npz")
    result={}
    for n,d in train.items():
        result[n]={}
        for field in BINS:
            f=d[field+"/moments"];v=held[n+"/"+field+"/moments"]
            row={}
            for tag,c,e,e2 in (("physical",0,1,3),("normalized",4,5,7)):
                avg=np.divide(f[:,e],f[:,c],out=np.zeros(len(f)),where=f[:,c]>0)
                bias=(2*avg*v[:,e]-v[:,c]*avg**2).sum()
                row[tag+"_held_mse_removed_by_fit_cell_means"]=float(bias/v[:,e2].sum())
                row[tag+"_held_observations_covered"]=float(v[f[:,c]>0,c].sum()/v[:,c].sum())
            result[n][field]=row
    raw=read(OUT/"bias_trace.json")["measures"]
    intervals={}
    for n in ARMS:
        ref=np.asarray(raw[n+"/plain"]["by_capture_batch_and_doc"]["batch00"])
        draws=np.random.default_rng(41004).integers(len(ref),size=(16000,len(ref)))
        intervals[n]={}
        for mode in ("conditional","conditional_offset","permuted","opposite"):
            v=np.asarray(raw[n+"/"+mode]["by_capture_batch_and_doc"]["batch00"])
            assert np.array_equal(v[:,0],ref[:,0])
            pct=1-v[:,1][draws].sum(1)/ref[:,1][draws].sum(1)
            intervals[n][mode]=dict(held_articles_improving=int((v[:,1]<ref[:,1]).sum()),
                proportional_sse_reduction=float(1-v[:,1].sum()/ref[:,1].sum()),paired_article_95=np.quantile(pct,[.025,.975]).tolist())
    save(OUT/"cross_document.json",dict(fit_marginal_held_dev=result,direct_sse=intervals,
         seed=41004,draws=16000))

if __name__=="__main__":run()
