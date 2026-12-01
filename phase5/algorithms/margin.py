"""Paired two-sided percentile intervals for relative perplexity against the project BF16 target."""
import argparse
import numpy as np
from analyze import get,label
from live5 import fromspec
from base import HERE,OUT,read,save
def main(model):
    plan=read(HERE/"freeze.json");arms=list(map(fromspec,plan["arms"][model]))
    ref=next(a for a in arms if a.method=="native");rows,_=get(model,"validation",ref)
    targets=np.array([x["tokens"] for x in rows]);nll=np.array([x["nll_sum"] for x in rows])
    idx=np.random.default_rng(51024).integers(len(rows),size=(16000,len(rows)));den=targets[idx].sum(1)
    out={}
    for a in arms:
        observed,_=get(model,"validation",a)
        assert [(x['id'],x['tokens']) for x in rows]==[(x['id'],x['tokens']) for x in observed]
        diff=np.array([x["nll_sum"] for x in observed])-nll
        ratio=np.exp(diff[idx].sum(1)/den);lo,hi=np.percentile(ratio,[2.5,97.5])
        out[label(a)]=dict(ppl_ratio_vs_native=np.exp(diff.sum()/targets.sum()).item(),low=float(lo),
                           high=float(hi),upper_95pct_interval_within_1p02=bool(hi<=1.02))
    save(OUT/(model+"_bf16_margin.json"),out)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('model',choices=['olmoe','granite']);main(p.parse_args().model)
