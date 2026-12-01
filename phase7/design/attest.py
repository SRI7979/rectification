"""Independent read-only reconstruction of each authorized fixed/futility decision."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from statistics import stdev

import mpmath as mp
import numpy as np

from common import ALPHA,ALL,BASE,HERE,MARGIN,MODELS,ROOT,locked,read,sha


def near(x,y):
    assert math.isclose(x,y,rel_tol=2e-10,abs_tol=2e-9),(x,y)


@lru_cache(None)
def critical(n,alpha):
    # Directly invert the regularized F statistic tail. Use bisection on the beta
    # coordinate before converting to Student t, unlike infer's t-coordinate search.
    df=n-1;a,b=0.,1.
    for _ in range(64):
        k=(a+b)/2
        if mp.betainc(df/2,.5,0,k,regularized=True)<2*alpha:a=k
        else:b=k
    z=(a+b)/2
    return math.sqrt(df*(1-z)/z)


def tests(arm):
    out=[("excess_nll","fp8_fp8","loss",1.,MARGIN,False),("bytes_minus_80pct_joint","fp8_fp8","wire",.8,0.,True)]
    if "ordinary" in arm:return out
    same="fp8_ordinary"+arm[-1]
    out.extend([("nll_minus_ordinary",same,"loss",1.,0.,False),("bytes_minus_100_5pct_ordinary",same,"wire",1.005,0.,True)])
    if arm.endswith("3"):out.extend([("nll_minus_four_bit_ordinary","fp8_ordinary4","loss",1.,0.,False),("bytes_minus_four_bit_ordinary","fp8_ordinary4","wire",1.,0.,True)])
    return out


def verify(look,spec,panel,decisions):
    d=decisions[look];fid=sha(HERE/"freeze.json")
    assert d["n"]==look and d["freeze_sha256"]==fid and d["rate_n"]==spec["rate_n"]
    assert sha(HERE/"panel.json")==spec["panel_sha256"]
    assert all(sha(ROOT/k)==v for k,v in spec["wp1_scorer"].items())
    prev=None;lower=0;batch_files={};seen={m:defaultdict(list) for m in MODELS}
    for n in spec["looks"]:
        if n>look:break
        cur=decisions[n]
        assert cur["previous_sha256"]==(sha(HERE/"looks"/f"look{lower:05}.json") if prev else None)
        for m in MODELS:
            names=ALL if prev is None else prev["required_arms"][m]
            if not names:continue
            for j in range(lower//8,n//8):
                f=ROOT/"phase7/frontier/results"/m/f"batch{j:05d}.json"
                shard=read(f);batch_files[str(f.relative_to(ROOT))]=sha(f)
                assert shard["look"]==n and shard["model"]==m and shard["freeze_sha256"]==fid
                assert shard["sources"]==spec["wp1_scorer"] and shard["batch"]==j
                assert set(shard["arms"])==set(names)==set(shard["methods"])
                subset=panel[j*8:(j+1)*8]
                signature=[{"id":row["id"],"cluster":row["cluster"],"ids":row["ids" if m=="olmoe" else "granite_ids"]} for row in subset]
                raw=json.dumps(signature,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf8")
                assert shard["input_sha256"]==hashlib.sha256(raw).hexdigest()
                for name,rows in shard["arms"].items():
                    assert len(rows)==8
                    for i,r in enumerate(rows):
                        source=panel[j*8+i]
                        assert source["id"]==r["id"] and source["cluster"]==r["cluster"]
                        targets=len(source["ids" if m=="olmoe" else "granite_ids"])-1
                        assert r["tokens"]==targets
                        seen[m][name].append((r["id"],targets,r["nll_sum"],r["return_bytes"]+r["dispatch_bytes"]))
        assert batch_files==cur["completed_batches"]
        prev=cur;lower=n
    checked=0
    for arm,pair in d["candidates"].items():
        for model,result in pair.items():
            n=result["n"];rec=seen[model];x=rec[arm][:n];t=[r[1] for r in x];assert len(t)==n
            assert result["fixed_n"]==spec["rate_n"][model][arm[-1]] and result["targets"]==sum(t)
            near(sum(z[3] for z in x)/sum(z[3] for z in rec["fp8_fp8"][:n]),result["bytes_ratio"])
            required=tests(arm)
            assert set(result["contrasts"])=={e[0] for e in required}
            invalid=[];futile=[]
            for label,ref,field,scale,threshold,inclusive in required:
                y=rec[ref][:n];assert all(r[:2]==q[:2] for r,q in zip(x,y))
                index=2 if field=="loss" else 3
                paired=[r[index]-scale*q[index] for r,q in zip(x,y)]
                avg=math.fsum(paired)/sum(t)
                err=stdev((v-avg*ni)/(sum(t)/n) for v,ni in zip(paired,t))/math.sqrt(n)
                b=result["contrasts"][label];near(b["estimate"],avg);near(b["se"],err)
                near(b["upper_t"],avg+err*critical(n,ALPHA))
                near(b["futility_lower_t"],avg-err*critical(n,.05/(8*2*6*len(spec["looks"]))))
                near(b["threshold"],threshold)
                if result["state"] in ("passed","failed"):
                    assert n==result["fixed_n"]
                    rng=np.random.default_rng(710075+n+(100000 if model=="granite" else 0))
                    vals=[];den=np.asarray(t);numer=np.asarray(paired)
                    for start in range(0,20000,128):
                        idx=rng.integers(n,size=(min(128,20000-start),n),dtype=np.int32)
                        vals.extend((numer[idx].sum(1)/den[idx].sum(1)).tolist())
                    boundary=float(np.quantile(vals,1-ALPHA));near(b["upper_bootstrap"],boundary)
                    bound=max(b["upper_t"],boundary)
                    if not (bound<=threshold if inclusive else bound<threshold):invalid.append(label)
                elif b["futility_lower_t"]>threshold:futile.append(label)
            state=result["state"]
            if state=="passed":assert not invalid
            elif state=="failed":assert invalid==result["reason"] and invalid
            elif state=="futile":assert futile==result["reason"] and futile
            elif state=="active":assert not futile and n<result["fixed_n"]
            elif state=="stopped_other_model":
                other=pair["granite" if model=="olmoe" else "olmoe"]
                assert other["state"] in ("failed","futile")
            else:raise ValueError(state)
            checked+=len(required)
    required={}
    for m in MODELS:
        names=set()
        for k,st in d["candidates"].items():
            if st[m]["state"]=="active":
                names.add(k);names.update(ref for _,ref,_,_,_,_ in tests(k));names.update(BASE)
        required[m]=[k for k in ALL if k in names]
    assert d["required_arms"]==required and (not any(required.values()))==d["stop"]
    assert d["all_final"]==d["stop"]
    assert d["next_look"]==(None if d["stop"] else spec["looks"][spec["looks"].index(look)+1])
    if not d["stop"]:assert d["outcome"]=="RUNNING" and d["winner"] is None
    if d["stop"]:
        win=[k for k,pair in d["candidates"].items() if all(s["state"]=="passed" for s in pair.values()) and "ordinary" not in k]
        wp4=all(s["state"]=="passed" for s in d["candidates"]["fp8_ordinary4"].values())
        assert d["outcome"]==("SUCCESS" if win else "PARTIAL" if wp4 else "FAIL")
        assert d["winner"]==(min(win,key=lambda k:(sum(z["bytes_ratio"] for z in d["candidates"][k].values()),k)) if win else None)
    return dict(n=look,verified=True,contrasts_checked=checked,batches=len(batch_files),
                decision_sha256=sha(HERE/"looks"/f"look{look:05}.json"),outcome=d["outcome"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--record",action="store_true");a=p.parse_args()
    spec=read(HERE/"freeze.json");panel=read(HERE/"panel.json")["items"]
    decisions={int(f.stem[4:]):read(f) for f in sorted((HERE/"looks").glob("look*.json"))}
    if not decisions:raise SystemExit("No authorized look has completed.")
    assert list(decisions)==spec["looks"][:len(decisions)]
    checked=[]
    for n in decisions:checked.append(verify(n,spec,panel,decisions))
    if a.record:locked(HERE/"attestations"/f"through{max(decisions):05d}.json",dict(source=sha(__file__),checks=checked))
    print(json.dumps(checked,indent=2))
