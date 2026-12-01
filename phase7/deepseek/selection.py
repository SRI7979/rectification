"""Validate the local selection and independently test the fixed third-architecture panel."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import mpmath
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
FREEZE="9793de556ef8f88f6c6b60ca7c98e6827e16d7f3d38fd779b3223051602b29d6"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def specification(design,decision,panel):
    spec,look=read(design),read(decision)
    assert sha(design)==look["freeze_sha256"]==FREEZE
    assert all(sha(ROOT/k)==h for k,h in (spec["design"]|spec["wp1_scorer"]).items())
    assert sha(panel)==spec["replication_panel_sha256"]
    previous=None
    for n in spec["looks"]:
        p=Path(design).parent/"looks"/f"look{n:05d}.json"
        state=read(p)
        assert state["n"]==n and state["freeze_sha256"]==FREEZE and state["previous_sha256"]==previous
        if state["stop"]:
            assert sha(p)==sha(decision) and state==look
            break
        previous=sha(p)
    else:
        raise ValueError("No terminal WP1 decision")
    if look["outcome"]!="SUCCESS" or not look["winner"]:
        raise ValueError("DeepSeek replication is conditional on a qualifying compensated WP1 winner")
    for file,h in look["completed_batches"].items():
        assert sha(ROOT/file)==h
    winner=look["winner"]
    assert winner in look["qualified"] and winner in spec["wp1_arms"] and "ordinary" not in winner
    assert all(v["state"]=="passed" for v in look["candidates"][winner].values())
    rate=winner[-1]
    names=list(dict.fromkeys(["fp8_fp8","fp8_ordinary4","fp8_ordinary"+rate,winner]))
    size=spec["replication_n"][rate]
    items=read(panel)["items"][:size]
    assert len({d["cluster"] for d in items})==len({d["id"] for d in items})==size
    return dict(arms=names,items=items,winner=winner,alpha=spec["wp1_one_sided_alpha_per_candidate"],
                margin=spec["wp1_margin"],replicates=spec["nominal_sensitivity_resamples"])


def t_quantile(df,alpha):
    lo,hi=0.,32.
    for _ in range(54):
        mid=(lo+hi)/2
        tail=.5*mpmath.betainc(df/2,.5,0,df/(df+mid*mid),regularized=True)
        if tail>alpha:lo=mid
        else:hi=mid
    return (lo+hi)/2


def analyze(output,design,decision,panel):
    plan=specification(design,decision,panel)
    complete=read(output/"complete.json")
    identity=read(output/"identity.json")
    assert identity["probe"] is False and identity["source"] and all(sha(ROOT/k)==h for k,h in identity["source"].items())
    assert complete["identity"]==sha(output/"identity.json") and identity["design"]==sha(design)
    assert identity["decision"]==sha(decision) and identity["panel"]==sha(panel)
    assert complete["n"]==len(plan["items"]) and complete["methods"]==plan["arms"]
    calibrated=None
    if any("pred" in a for a in plan["arms"]):
        path=output/"calibration.json"
        fit=read(path)
        assert fit["identity"]==identity and len(fit["weights"])==26 and all(sha(output/f)==h for f,h in fit["weights"].items())
        calibrated=sha(path)
    assert complete["calibration_sha256"]==calibrated
    metrics={}
    rows=[]
    for i,d in enumerate(plan["items"]):
        p=output/"articles"/f"{i:05d}.json"
        assert sha(p)==complete["article_files"][p.name]
        obj=read(p)
        assert obj["id"]==d["id"] and obj["native_exact"] and obj["identity"]==complete["identity"]
        assert obj["calibration_sha256"]==calibrated
        data=obj["methods"]
        assert list(data)==["native",*plan["arms"]]
        for name,v in data.items():
            assert v["n"]==data["native"]["n"]>0 and v["max_endpoint_error"]==0
            if name!="native":
                assert v["dispatch_bytes"]==2096*v["messages"]+5*v["remote_slots"]
                rate=2096 if name=="fp8_fp8" else 16+2048*int(name[-1])//8+128
                assert v["return_bytes"]==rate*v["messages"]
            sums=metrics.setdefault(name,{k:0 for k in ("n","nll_sum","correct","routes","route_changed","logit_sse","logit_elements","return_bytes","dispatch_bytes")})
            for k in v.keys() & sums.keys():sums[k]+=v[k]
            sums["max_ledger_B"]=max(sums.get("max_ledger_B",0),v["ledger_allocation"])
        rows.append(data)
    def col(k,field):return np.array([row[k][field] for row in rows],dtype=float)
    def bytes_(k):return col(k,"dispatch_bytes")+col(k,"return_bytes")
    w,j=plan["winner"],"fp8_fp8"
    o="fp8_ordinary"+w[-1]
    contrasts=[("nll_vs_joint",col(w,"nll_sum")-col(j,"nll_sum"),plan["margin"],False),
               ("byte_budget",bytes_(w)-.8*bytes_(j),0.,True),
               ("nll_vs_same_rate",col(w,"nll_sum")-col(o,"nll_sum"),0.,False),
               ("matched_byte_budget",bytes_(w)-1.005*bytes_(o),0.,True)]
    if w.endswith("3"):
        contrasts.extend([("nll_vs_four",col(w,"nll_sum")-col("fp8_ordinary4","nll_sum"),0.,False),
                         ("bytes_vs_four",bytes_(w)-bytes_("fp8_ordinary4"),0.,True)])
    D=np.column_stack([r[1] for r in contrasts])
    n=col(w,"n")
    est=D.sum(0)/n.sum()
    se=((D-est*n[:,None])/n.mean()).std(0,ddof=1)/math.sqrt(len(n))
    alpha=plan["alpha"]
    ub=est+se*t_quantile(len(n)-1,alpha)
    rng=np.random.default_rng(710075+len(n)+200000)
    samples=[]
    for start in range(0,plan["replicates"],64):
        ids=rng.integers(len(n),size=(min(64,plan["replicates"]-start),len(n)))
        samples.append(D[ids].sum(1)/n[ids].sum(1)[:,None])
    boot=np.quantile(np.concatenate(samples),1-alpha,axis=0)
    result={}
    for i,(name,_,threshold,inclusive) in enumerate(contrasts):
        worst=max(boot[i],ub[i])
        result[name]=dict(estimate=est[i],upper_t=ub[i],upper_bootstrap=boot[i],threshold=threshold,
                          passed=bool(worst<=threshold if inclusive else worst<threshold))
    for m in metrics.values():
        m["ppl"]=math.exp(m["nll_sum"]/m["n"])
        m["accuracy"]=m["correct"]/m["n"]
        m["route_change_fraction"]=m["route_changed"]/m["routes"]
        m["logit_rmse"]=math.sqrt(m["logit_sse"]/m["logit_elements"])
        m["both_bytes_per_target"]=(m["dispatch_bytes"]+m["return_bytes"])/m["n"]
    return dict(complete_sha256=sha(output/"complete.json"),winner=w,articles=len(n),targets=int(n.sum()),
                metrics=metrics,contrasts=result,replicated=all(d["passed"] for d in result.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ["output","design","decision","panel"]:parser.add_argument("--"+key,type=Path,required=True)
    a=parser.parse_args()
    print(json.dumps(analyze(a.output,a.design,a.decision,a.panel),indent=2,allow_nan=False))
