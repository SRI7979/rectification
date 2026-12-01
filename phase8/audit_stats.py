"""Independently verify article rows, fresh endpoints, t bounds, and whole-article bootstrap bounds."""
import hashlib
import json
import math
from pathlib import Path
import sys
import mpmath as mp
import numpy as np
H=Path(__file__).resolve().parent; R=H.parent
sys.path.insert(0,str(H/"design"))
from io8 import sha,lock,read
def near(x,y,atol=2e-8):
    if not math.isclose(x,y,rel_tol=2e-11,abs_tol=atol):raise ValueError(f"Values differ: {x} vs {y}")
def check_model(m,stage):
    rel=H/"design"/(stage+"-lock.json");manifest=read(rel)
    expected=read(H/"design/inputs"/(m+"-confirm.json" if stage=="confirm" else "robust.json"))["items"]
    table=read(H/"design/methods"/(m+".json"))
    roles=manifest["roles"][m];rows={k:[] for k in table};seen=0;depth=16 if m=="olmoe" else 24
    for f in sorted((H/"codec/results"/stage/m).glob("batch*.json")):
        b=read(f);ident=b["identity"]
        assert ident["sources"]==manifest["scorer_per_model"][m] and ident["release_sha256"]==sha(rel)
        assert set(b["arms"])==set(table)
        host_ids=expected[seen:seen+len(ident["ids"])];seen+=len(host_ids)
        assert [d["id"] for d in host_ids]==ident["ids"]
        for arm in table:
            for d,r in zip(host_ids,b["arms"][arm],strict=True):
                n=len(d["ids" if m=="olmoe" else "granite_ids"])
                assert (r["id"],r["cluster"],r["tokens"],r["routes"])==(d["id"],d["cluster"],n-1,n*depth)
                assert r["dispatch_bytes"]==sum(r["layers"]["dispatch_bytes"]) and r["return_bytes"]==sum(r["layers"]["return_bytes"])
                assert r["route_changed"]==sum(r["layer_route_changes"]) and r["layer_route_changes"][0]==0
                assert 0<=r["correct"]<=n-1 and r["messages"]<=r["remote_expert_slots"]<=8*r["messages"]
                if arm=="bf16_grouped":assert r["logit_sse"]==r["route_changed"]==r["top1_changed"]==0
                rows[arm].append(r)
    assert seen==len(expected)==len({r["cluster"] for r in expected})
    if stage=="robust":return dict(articles=seen,arms=list(table),checks="IDs, routes, both legs, counts")
    official=read(H/"results/confirm.json")["models"][m];n=seen; t=np.array([r["tokens"] for r in rows[roles["finalist"]]])
    f=rows[roles["finalist"]];z=[]
    for c in ("primary","ordinary"):
        o=rows[roles[c]]
        for kind in ("nll","cost"):
            mult=1 if kind=="nll" else (.9 if c=="primary" else 1.005)
            vals=lambda r:r["nll_sum"] if kind=="nll" else r["dispatch_bytes"]+r["return_bytes"]
            delta=np.array([vals(a)-mult*vals(b) for a,b in zip(f,o)]);z.append(delta)
            theta=math.fsum(delta)/sum(t)
            se=math.sqrt(math.fsum((delta-theta*t)**2)/(n-1)*n)/sum(t)
            res=official["endpoints"][f"{c}_{kind}"];near(theta,res["estimate"]);near(se,res["se"])
            if se:
                q=(res["upper_t"]-theta)/se
                prob=mp.betainc((n-1)/2,.5,0,(n-1)/(n-1+q*q),regularized=True)/2
                near(float(prob),.00625,1e-7)
            else:near(res["upper_t"],theta)
    rng=np.random.default_rng(808800+n);boot=np.empty((20000,4))
    for start in range(0,len(boot),20):
        ix=rng.integers(n,size=(20,n));count=t[ix].sum(1)
        for j,delta in enumerate(z):boot[start:start+20,j]=delta[ix].sum(1)/count
    for j,k in enumerate(("primary_nll","primary_cost","ordinary_nll","ordinary_cost")):
        res=official["endpoints"][k];u=float(np.quantile(boot[:,j],.99375));near(u,res["upper_article_bootstrap"])
        assert res["passed"]==((max(u,res["upper_t"])<res["threshold"]) if k.endswith("nll") else (max(u,res["upper_t"])<=res["threshold"]))
    return dict(articles=seen,targets=int(t.sum()),paired_endpoints=4,bootstrap_draws=20000)
def main():
    result={}
    for s in ("confirm","robust"):
        if not (H/"results"/(s+".json")).exists():raise SystemExit("Completed endpoint reports required before audit")
        result[s]={m:check_model(m,s) for m in ("olmoe","granite")}
    lock(H/"results/audit_stats.json",result);print(result)
if __name__=="__main__":main()
