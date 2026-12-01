"""Fixed-N WP3 scoring and paired inference, enabled only by physical identity and latency evidence."""
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import mpmath
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DESIGN = ROOT / "phase7/design"
OUT = HERE / "results/confirmation"
BATCH = 8
ARCH = ("olmoe", "granite")
sys.path.insert(0, str(ROOT / "phase7/frontier"))
from model import GROUPED, FIXED, METHODS, load, score, shared
sys.path.insert(0, str(HERE))
from fixed import weight_path
from verify import audit

FP = METHODS["fp8_pred_cr4"]
ARMS = (GROUPED, FP, FIXED)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def body_id(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def eligible():
    freeze = shared.read(DESIGN / "freeze.json")
    registration = sha(DESIGN / "freeze.json")
    assert sha(DESIGN / "panel.json") == freeze["panel_sha256"]
    assert freeze["wp3_n"] == 2360 and freeze["wp3_margin"] == .003
    assert freeze["wp3_alpha_per_model"] == .025 and freeze["nominal_sensitivity_resamples"] == 20000
    assert all(sha(ROOT/p) == h for p,h in (freeze["design"] | freeze["wp1_scorer"]).items())
    # No entry, including resume or inference, can use a self-reported boolean alone.
    verdict = audit()
    if not verdict["fresh_quality_eligible"]:
        raise ValueError("Integer predictor failed its identity or latency gate. Fresh evaluation is closed.")
    stored = shared.read(HERE / "results/audit.json")
    assert verdict == stored
    terminal = sorted((DESIGN / "looks").glob("look*.json"))
    if not terminal:
        raise ValueError("WP1 has not reached its terminal gate.")
    history = None
    for decision in terminal:
        d = shared.read(decision)
        assert d["previous_sha256"] == history and d["freeze_sha256"] == registration
        history = sha(decision)
        if d["stop"] and decision != terminal[-1]:
            raise ValueError("Records extend past the terminal look.")
    if not d["stop"] or d["outcome"] not in ("FAIL", "PARTIAL", "SUCCESS"):
        raise ValueError("WP1 must reach a terminal decision before this continuation.")
    sources = [Path(__file__).resolve(), HERE/"fixed.py", HERE/"verify.py", HERE/"PROTOCOL.md",
               HERE/"results/exact.json", HERE/"results/latency.json", HERE/"results/audit.json",
               ROOT/"phase7/frontier/model.py", ROOT/"phase6/sideinfo/layer.py",
               ROOT/"phase6/sideinfo/protocol.py", ROOT/"phase4/prediction.py",
               ROOT/"phase4/wire4.py", ROOT/"rectification_v1/method.py"]
    common = dict(freeze=registration, terminal_look=history, panel=freeze["panel_sha256"],
                  sources={str(p.relative_to(ROOT)):sha(p) for p in sources},
                  methods={a.name:a.spec() for a in ARMS})
    return freeze,common,shared.read(DESIGN / "panel.json")["items"][:freeze["wp3_n"]]


def setup(model, common, panel):
    docs = [dict(id=d["id"], cluster=d["cluster"], ids=d["ids"] if model=="olmoe" else d["granite_ids"]) for d in panel]
    assert len(docs)==len({r["cluster"] for r in docs})==len({r["id"] for r in docs})==2360
    return docs,common | dict(architecture=model, parameters={
        str(p.relative_to(ROOT)):sha(p) for p in (weight_path(model,i) for i in range(16 if model=="olmoe" else 24))})


def expected(i, docs, identity):
    return dict(batch=i, study=body_id(identity), documents=body_id(docs))


def check(batch, control, docs):
    assert all(batch[k] == x for k,x in control.items())
    assert list(batch["arms"])==[a.name for a in ARMS]
    for arm,rows in batch["arms"].items():
        assert [(r["id"], r["cluster"], r["tokens"]) for r in rows]==[(d["id"],d["cluster"],len(d["ids"])-1) for d in docs]
        assert all(r["tokens"]>0 and r["messages"]>0 and not any(r["layers"]["mismatch_sse"]) for r in rows)
    return batch["arms"]


def collect(model, threads, start, end, stride):
    _,common,panel=eligible()
    docs,identity=setup(model,common,panel)
    end = len(docs)//BATCH if end is None else end
    assert 0<=start<end<=len(docs)//BATCH and threads>0 and stride>0
    path=OUT/model
    path.mkdir(exist_ok=True,parents=True)
    net=None
    for i in range(start,end,stride):
        target=path/f"batch{i:05d}.json"
        lock=Path(tempfile.gettempdir())/("rect7-wp3-"+body_id(str(target))+".lock")
        sub=docs[i*BATCH:(i+1)*BATCH]
        fields=expected(i,sub,identity)
        with lock.open("a+") as fd:
            fcntl.flock(fd,fcntl.LOCK_EX)
            if target.exists():
                check(shared.read(target),fields,sub)
                continue
            if net is None:net=load(model,threads)
            rows,tag=score(net,model,sub,ARMS)
            data=fields | dict(input_tag=tag,arms=rows)
            check(data,fields,sub)
            shared.write(target,data)
            print(f"{model} integer confirmation batch {i} complete",flush=True)


def critical(df, alpha):
    a,b=0.,32.
    for _ in range(55):
        mid=(a+b)/2
        tail=.5*mpmath.betainc(df/2,.5,0,df/(df+mid*mid),regularized=True)
        if tail>alpha:a=mid
        else:b=mid
    return (a+b)/2


def bounds(delta, n, alpha, limit, bootstrap, seed):
    q=delta.sum()/n.sum()
    se=((delta-q*n)/n.mean()).std(ddof=1)/math.sqrt(len(n))
    upper_t=float(q+critical(len(n)-1,alpha)*se)
    sample=[]
    rng=np.random.default_rng(seed)
    for j in range(0,bootstrap,80):
        ix=rng.integers(len(n),size=(min(bootstrap-j,80),len(n)),dtype=np.int32)
        sample.append(delta[ix].sum(1)/n[ix].sum(1))
    upper_boot=float(np.quantile(np.concatenate(sample),1-alpha))
    return dict(delta_nll=float(q),upper_t=upper_t,upper_bootstrap=upper_boot,bootstrap_seed=seed,
                alpha=alpha,margin=limit,passed=max(upper_t,upper_boot)<=limit)


def summarize():
    freeze,common,panel=eligible()
    per_model={}
    for model in ARCH:
        docs,ident=setup(model,common,panel)
        rows={a.name:[] for a in ARMS}
        digests={}
        for i in range(len(docs)//BATCH):
            sub=docs[i*BATCH:(i+1)*BATCH]
            file=OUT/model/f"batch{i:05d}.json"
            data=check(shared.read(file),expected(i,sub,ident),sub)
            digests[file.name]=sha(file)
            for k in rows:rows[k].extend(data[k])
        n=np.array([r['tokens'] for r in rows[FP.name]])
        metrics={}
        for k,rs in rows.items():
            total=sum(r['nll_sum'] for r in rs)
            metrics[k]=dict(targets=int(n.sum()),nll=total/n.sum(),ppl=math.exp(total/n.sum()),
                accuracy=sum(r['correct'] for r in rs)/n.sum(),
                application_bytes=sum(r['dispatch_bytes']+r['return_bytes'] for r in rs),
                changed_routes=sum(r['route_changed'] for r in rs),routes=sum(r['routes'] for r in rs))
        d=np.array([x['nll_sum']-y['nll_sum'] for x,y in zip(rows[FIXED.name],rows[FP.name])])
        result=bounds(d,n,freeze['wp3_alpha_per_model'],freeze['wp3_margin'],freeze['nominal_sensitivity_resamples'],
                      718359 + int(model=="granite"))
        per_model[model]=dict(articles=len(n),quality_gate=result,metrics=metrics,study=ident,batches=digests)
    result=dict(models=per_model,passed=all(a['quality_gate']['passed'] for a in per_model.values()))
    dest=OUT/"summary.json"
    if dest.exists():assert shared.read(dest)==result
    else:shared.write(dest,result)
    print(f"Both-model integer qualification: {result['passed']}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=(*ARCH,'analyze'))
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--start',type=int,default=0)
    p.add_argument('--end',type=int)
    p.add_argument('--stride',type=int,default=1)
    a=p.parse_args()
    if a.command=='analyze':summarize()
    else:collect(a.command,a.threads,a.start,a.end,a.stride)
