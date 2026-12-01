"""Predeclared paired gates; evaluate only complete looks and bind every decision to its inputs."""
import argparse
from functools import lru_cache
import hashlib
import json
import math
import mpmath
import numpy as np
from common import ALL, ALPHA, BASE, HERE, MARGIN, MODELS, ROOT, locked, read, sha

RAW=ROOT/"phase7/frontier/results"
BOOT=20000


@lru_cache(None)
def tcrit(df,alpha):
    low,high=0.,32.
    for _ in range(48):
        q=(low+high)/2
        tail=.5*mpmath.betainc(df/2,.5,0,df/(df+q*q),regularized=True)
        if tail>alpha:low=q
        else:high=q
    return (low+high)/2


def canonical(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def names_for(n,model,spec,previous):
    if n==spec["looks"][0]:return ALL
    return previous["required_arms"][model]


def load_rows(model,n,spec,docs,design_id,history):
    keys=ALL
    output={k:[] for k in keys}
    previous=None;start=0;files={}
    for look in spec["looks"]:
        if look>n:break
        names=names_for(look,model,spec,previous)
        if names:
            for j in range(start//8,look//8):
                path=RAW/model/f"batch{j:05d}.json"
                x=read(path);files[str(path.relative_to(ROOT))]=sha(path)
                assert x["model"]==model and x["look"]==look and x["batch"]==j
                assert x["freeze_sha256"]==design_id and x["sources"]==spec["wp1_scorer"]
                assert set(x["arms"])==set(x["methods"])==set(names)
                window=[dict(id=d["id"],cluster=d["cluster"],ids=d["ids"] if model=="olmoe" else d["granite_ids"]) for d in docs[j*8:(j+1)*8]]
                assert x["input_sha256"]==canonical(window)
                for k,rows in x["arms"].items():
                    assert len(rows)==len(window)==8
                    assert all(r["id"]==d["id"] and r["cluster"]==d["cluster"] and r["tokens"]==len(d["ids"])-1 for r,d in zip(rows,window))
                    for r in rows:
                        by=r["dispatch_bytes"]+r["return_bytes"]
                        assert r["tokens"]>0 and np.isfinite(r["nll_sum"]) and r["nll_sum"]>=0 and by>0
                        output[k].append([r["tokens"],r["nll_sum"],by])
        start=look
        if look<n:previous=history[look]
    return {k:np.asarray(v,dtype=np.float64) for k,v in output.items() if v},files


def matrix(k,data,n):
    # Paired numerator, threshold and boundary-equality allowance for each endpoint.
    c=data[k][:n];j=data["fp8_fp8"][:n]
    assert np.array_equal(c[:,0],j[:,0])
    records=[("excess_nll",c[:,1]-j[:,1],MARGIN,False),("bytes_minus_80pct_joint",c[:,2]-.8*j[:,2],0.,True)]
    if "ordinary" not in k:
        same=data["fp8_ordinary"+k[-1]][:n]
        assert np.array_equal(same[:,0],c[:,0])
        records.extend([("nll_minus_ordinary",c[:,1]-same[:,1],0.,False),
                        ("bytes_minus_100_5pct_ordinary",c[:,2]-1.005*same[:,2],0.,True)])
        if k.endswith("3"):
            four=data["fp8_ordinary4"][:n]
            assert np.array_equal(four[:,0],c[:,0])
            records.extend([("nll_minus_four_bit_ordinary",c[:,1]-four[:,1],0.,False),
                            ("bytes_minus_four_bit_ordinary",c[:,2]-four[:,2],0.,True)])
    return records,c[:,0],c[:,2].sum()/j[:,2].sum()


def check_arm(model,k,data,n,final_n,nlooks):
    assert n<=final_n and len(data[k])==n
    rec,den,ratio=matrix(k,data,n)
    vec=np.stack([r[1] for r in rec],axis=1)
    points=vec.sum(0)/den.sum()
    se=((vec-den[:,None]*points)/den.mean()).std(0,ddof=1)/math.sqrt(n)
    upper=points+tcrit(n-1,ALPHA)*se
    lower=points-tcrit(n-1,.05/(8*2*6*nlooks))*se
    at_final=n==final_n
    bounds=None
    if at_final:
        rng=np.random.default_rng(710075+n+(100000 if model=="granite" else 0))
        bank=[]
        for start in range(0,BOOT,128):
            idx=rng.integers(n,size=(min(128,BOOT-start),n),dtype=np.int32)
            bank.append(vec[idx].sum(1)/den[idx].sum(1)[:,None])
        bounds=np.quantile(np.concatenate(bank),1-ALPHA,axis=0)
    details={}
    for i,(label,_,limit,equal) in enumerate(rec):
        d=dict(estimate=float(points[i]),se=float(se[i]),threshold=limit,upper_t=float(upper[i]),futility_lower_t=float(lower[i]))
        if at_final:
            d["upper_bootstrap"]=float(bounds[i]);worst=max(upper[i],bounds[i])
            d["pass"]=bool(worst<=limit if equal else worst<limit)
        details[label]=d
    reasons=([key for key,d in details.items() if not d["pass"]] if at_final else
             [key for key,d in details.items() if d["futility_lower_t"]>d["threshold"]])
    state=("failed" if reasons else "passed") if at_final else ("futile" if reasons else "active")
    return dict(state=state,n=n,fixed_n=final_n,targets=int(den.sum()),bytes_ratio=float(ratio),reason=reasons,contrasts=details)


def next_arms(candidates,model):
    needed=set()
    for k,states in candidates.items():
        if states[model]["state"]!="active":continue
        needed.add(k)
        if "ordinary" not in k:
            needed.add("fp8_ordinary"+k[-1])
            if k.endswith("3"):needed.add("fp8_ordinary4")
    if needed:needed.update(BASE)
    return [k for k in ALL if k in needed]


def run(n):
    freeze=HERE/"freeze.json";spec=read(freeze);fid=sha(freeze)
    assert spec["analysis_sha256"]==sha(__file__)
    assert spec["panel_sha256"]==sha(HERE/"panel.json")
    assert n in spec["looks"] and all(sha(ROOT/f)==h for f,h in spec["wp1_scorer"].items())
    docs=read(HERE/"panel.json")["items"]
    history={};prev=None;prev_sha=None
    for look in spec["looks"]:
        if look>=n:break
        p=HERE/"looks"/f"look{look:05d}.json";old=read(p)
        assert old["n"]==look and old["freeze_sha256"]==fid and not old["stop"] and old["previous_sha256"]==prev_sha
        history[look]=old;prev=old;prev_sha=sha(p)
    if prev is not None:assert prev["next_look"]==n
    report={k:{} for k in ALL if k not in BASE};allsrc={}
    for m in MODELS:
        data,files=load_rows(m,n,spec,docs,fid,history);allsrc.update(files)
        for k in report:
            if prev is not None and prev["candidates"][k][m]["state"]!="active":
                report[k][m]=prev["candidates"][k][m]
            else:
                report[k][m]=check_arm(m,k,data,n,spec["rate_n"][m][k[-1]],len(spec["looks"]))
    # An arm requires both models. No observations from either model can resurrect a stopped pair.
    for k,states in report.items():
        if any(s["state"] in ("failed","futile","stopped_other_model") for s in states.values()):
            for m in MODELS:
                if states[m]["state"]=="active":states[m]["state"]="stopped_other_model"
    required={m:next_arms(report,m) for m in MODELS};stop=not any(required.values())
    fully=[k for k,v in report.items() if all(s["state"]=="passed" for s in v.values())]
    qualified=[k for k in fully if "ordinary" not in k]
    winner=None
    if not stop:outcome="RUNNING"
    elif qualified:
        outcome="SUCCESS"
        winner=min(qualified,key=lambda k:(sum(s["bytes_ratio"] for s in report[k].values())/2,k))
    elif "fp8_ordinary4" in fully:outcome="PARTIAL"
    else:outcome="FAIL"
    return dict(n=n,freeze_sha256=fid,previous_sha256=prev_sha,rate_n=spec["rate_n"],
                stop=stop,all_final=stop,outcome=outcome,winner=winner,qualified=qualified,
                next_look=None if stop else spec["looks"][spec["looks"].index(n)+1],
                required_arms=required,candidates=report,completed_batches=allsrc)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--n",type=int,required=True);p.add_argument("--record",action="store_true")
    args=p.parse_args();result=run(args.n)
    if args.record:locked(HERE/"looks"/f"look{args.n:05d}.json",result)
    print(json.dumps({k:result[k] for k in ("n","outcome","winner","next_look","required_arms")},indent=2))
