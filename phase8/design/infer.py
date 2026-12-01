"""Fixed whole-article paired analysis for Phase 8; read complete released panels only."""
import argparse
from functools import lru_cache
import math
from pathlib import Path
import mpmath as mp
import numpy as np
from io8 import HOME8,ROOT,lock,read,sha
D=HOME8/"design"
MARGIN=math.log1p(.005)
ALPHA=.00625
DRAWS=20000
TOTAL=("dispatch_bytes","return_bytes")
def total(r):return sum(r[k] for k in TOTAL)
def load_rows(folder,items,methods=None,release=None,model=None,stage=None):
    collected={}; ids=[]
    for j,f in enumerate(sorted(Path(folder).glob("batch*.json"))):
        rec=read(f); head=rec["identity"]; arms=rec["arms"]
        if head["batch"]!=j or set(arms)!=set(methods or arms):raise ValueError(f"Incomplete or inconsistent arms at {f}")
        if release and (head["release_sha256"]!=sha(release) or head["stage"]!=stage or head["model"]!=model):
            raise ValueError(f"Unexpected release at {f}")
        for name,rs in arms.items():
            if [r["id"] for r in rs]!=head["ids"]:raise ValueError(f"Unpaired rows at {f}")
            if not all(math.isfinite(r["nll_sum"]) and r["tokens"]>=1 for r in rs):raise ValueError(f"Invalid row at {f}")
            collected.setdefault(name,[]).extend(rs)
        ids.extend(head["ids"])
    if ids!=[d["id"] for d in items] or len(ids)!=len(set(ids)):raise ValueError(f"Incomplete article panel {folder}")
    if len({d["cluster"] for d in items})!=len(items):raise ValueError("Repeated article")
    for rs in collected.values():
        if model and any(r["tokens"]!=len(d["granite_ids" if model=="granite" else "ids"])-1 for r,d in zip(rs,items)):
            raise ValueError("Target count")
    return collected
@lru_cache(maxsize=8)
def critical(df):
    lo,hi=0.,16.
    for _ in range(65):
        q=(lo+hi)/2
        tail=.5*mp.betainc(df/2,.5,0,df/(df+q*q),regularized=True)
        if tail>ALPHA:lo=q
        else:hi=q
    return (lo+hi)/2
def bounds(dist):return np.quantile(dist,[.025,.975]).tolist()
def study(rows,roles,formal=True):
    names=list(rows); n=len(next(iter(rows.values())))
    keys=["tokens","nll_sum","correct","logit_sse","nlogits","route_changed","routes","top1_changed","dispatch_bytes","return_bytes","messages","remote_expert_slots"]
    # The same multinomial draw is used for every method, metric and ratio in a replicate.
    a=np.asarray([[[r[k] for k in keys] for r in rows[m]] for m in names],dtype=np.float64)
    assert a.shape==(len(names),n,len(keys)) and np.all(a[:,:,0]==a[0,:,0])
    original=a.sum(axis=1)
    draws=np.empty((DRAWS,len(names),len(keys)))
    flat=a.transpose(1,0,2).reshape(n,-1)
    rng=np.random.default_rng(808800+n)
    for i in range(0,DRAWS,100):
        chosen=rng.integers(0,n,size=(100,n))
        counts=np.bincount((chosen+n*np.arange(100)[:,None]).ravel(),minlength=n*100).reshape(100,n)
        draws[i:i+100]=(counts@flat).reshape(100,len(names),len(keys))
    def metrics(x):
        tokens,loss,hit,ss,nl,changed,route,top,d,r,msg,slot=np.moveaxis(x,-1,0)
        return dict(nll=loss/tokens,ppl=np.exp(loss/tokens),accuracy=hit/tokens,logit_rmse=np.sqrt(ss/nl),
                    routing_change=changed/route,top1_change=top/tokens,dispatch_per_target=d/tokens,
                    return_per_target=r/tokens,bytes_per_target=(d+r)/tokens,messages_per_target=msg/tokens,
                    slots_per_message=slot/msg)
    arm_data={}; all_metrics={}; all_dist={}
    for j,m in enumerate(names):
        point=metrics(original[j]);draw=metrics(draws[:,j,:]);all_metrics[m]=point;all_dist[m]=draw
        arm_data[m]=dict(articles=n,targets=int(original[j,0]),total_bytes=int(original[j,8]+original[j,9]),
                         dispatch_bytes=int(original[j,8]),return_bytes=int(original[j,9]),
                         max_ledger_bytes_per_batch=max(r["state_peak_bytes"] for r in rows[m]),
                         metrics={k:dict(estimate=float(v),ci95=bounds(draw[k])) for k,v in point.items()})
    fs=roles["finalist"];pair={};endpoints={}
    for comp_role in ("primary","ordinary"):
        cs=roles[comp_role];fm,cm=all_metrics[fs],all_metrics[cs];fd,cd=all_dist[fs],all_dist[cs]
        pair[comp_role]={k:dict(estimate=float(fm[k]-cm[k]),ci95=bounds(fd[k]-cd[k])) for k in fm}
        pair[comp_role]["fraction_bytes_saved"]=dict(estimate=float(1-fm["bytes_per_target"]/cm["bytes_per_target"]),
                        ci95=bounds(1-fd["bytes_per_target"]/cd["bytes_per_target"]))
        if formal:
            j,h=names.index(fs),names.index(cs);tokens=a[j,:,0]
            for endpoint,fn,metric,factor,limit,strict in [
                    ("nll",lambda z:z[:,1],"nll",1.,MARGIN if comp_role=="primary" else 0.,True),
                    ("cost",lambda z:z[:,8]+z[:,9],"bytes_per_target",.90 if comp_role=="primary" else 1.005,0.,False)]:
                diff=fn(a[j])-factor*fn(a[h]);p=float(diff.sum()/tokens.sum())
                se=float(((diff-p*tokens)/tokens.mean()).std(ddof=1)/math.sqrt(n))
                u=p+critical(n-1)*se;b=float(np.quantile(fd[metric]-factor*cd[metric],1-ALPHA))
                passed=max(u,b)<limit if strict else max(u,b)<=limit
                endpoints[f"{comp_role}_{endpoint}"]=dict(estimate=p,se=se,upper_t=u,upper_article_bootstrap=b,threshold=limit,passed=bool(passed))
    return dict(articles=n,roles=roles,arms=arm_data,paired=pair,endpoints=endpoints)
def run(stage):
    release=D/(stage+"-lock.json");reg=read(release)
    designs={}; models=("olmoe","granite")
    for m in models:
        docs=D/"inputs"/(m+"-confirm.json" if stage=="confirm" else "robust.json")
        methods=D/"methods"/(m+".json")
        assert reg["inputs"][m]==dict(docs_sha256=sha(docs),methods_sha256=sha(methods))
        rows=load_rows(HOME8/"codec/results"/stage/m,read(docs)["items"],read(methods),release,m,stage)
        roles=reg["roles"][m]
        if stage=="confirm":designs[m]=study(rows,roles)
        else:
            subsets={"wiki512":slice(0,4),"wiki2048":slice(4,6),"python":slice(6,None)}
            designs[m]={g:study({k:r[sel] for k,r in rows.items()},roles,False) for g,sel in subsets.items()}
    lock(HOME8/"results"/(stage+".json"),dict(stage=stage,models=designs,release_sha256=sha(release),bootstrap_draws=DRAWS,alpha=ALPHA,margin=MARGIN))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("stage",choices=["confirm","robust"]);run(ap.parse_args().stage)
