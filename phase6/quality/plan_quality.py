"""Candidate selection, power and source-disjoint confirmation windows."""
import argparse
from functools import lru_cache
import math
from statistics import NormalDist
import numpy as np
import mpmath as mp
from run_quality import ARMS,HERE,ROOT,CACHE4,AutoTokenizer,asdict,digest,filehash,locked,parts4,paths,read

import historical_control

MARGIN=math.log(1.02)
ALT=math.log(1.01)
P=HERE/"results"
MODELS=("olmoe","granite")
@lru_cache(None)
def t_bound(df,alpha):
    lo,hi=0.,16.
    for _ in range(46):
        z=(lo+hi)/2
        tail=.5*mp.betainc(df/2,.5,0,df/(df+z*z),regularized=True)
        if tail>alpha:lo=z
        else:hi=z
    return (lo+hi)/2
def t975(df):return t_bound(df,.025)
def ordered(model,stage,arm):
    dest,manifest=paths(model,stage)
    files=sorted(dest.glob(f"batch*-{arm}.json"))
    if not files:raise FileNotFoundError((model,stage,arm))
    out=[]
    for i,f in enumerate(files):
        r=read(f)
        assert f.name==f"batch{i:03}-{arm}.json" and r["arm"]==asdict(ARMS[arm])
        assert r["implementation"]==digest() and r["inputs_sha256"]==filehash(manifest)
        out+=r["rows"]
    assert [r["id"] for r in out]==[r["id"] for r in read(manifest)["items"]]
    return out
def loss_rows(rows):
    return np.array([r["nll_sum"] for r in rows]),np.array([r["n"] for r in rows])
def contrast(rows,ref):
    x,n=loss_rows(rows);base,n2=loss_rows(ref)
    assert np.array_equal(n,n2)
    influence=(x-base-n*((x-base).sum()/n.sum()))/n.mean()
    sd=float(np.std(influence,ddof=1))
    delta=float((x-base).sum()/n.sum());se=sd/math.sqrt(len(n))
    return dict(nll_delta=delta,influence_sd=sd,standard_error=se,upper=delta+t975(len(n)-1)*se)
def qualifies3(model):
    ref=ordered(model,"dev","native")
    return all(contrast(ordered(model,"dev",k),ref)["upper"]<MARGIN for k in ("stateless3","predictive3"))
def design(model):
    dest,manifest=paths(model,"dev")
    grouped=["stateless3","predictive3","p3stateless3","p3predictive3"]
    if not qualifies3(model):grouped+=["fitpredict3","fitpredict4"]
    ref=ordered(model,"dev","native")
    options={}
    width=2048 if model=="olmoe" else 1024
    for k in grouped:
        rows=ordered(model,"dev",k)
        options[k]=contrast(rows,ref)|dict(packet_bytes=sum(parts4(ARMS[k],width)))
    candidates=[k for k in grouped if options[k]["upper"]<MARGIN]
    if candidates:choice=min(candidates,key=lambda k:(options[k]["packet_bytes"],options[k]["nll_delta"]))
    else:choice=min(grouped,key=lambda k:options[k]["nll_delta"])
    ordinary={"p3predictive3":"p3ordinary3","p3stateless3":"p3ordinary3","fitpredict4":"fit4","fitpredict3":"fit3","predictive3":"ordinary3","stateless3":"ordinary3"}
    arms=["native",choice,ordinary[choice],"temporal3","predictive3","rotated2","predictive2","p3ordinary3","p3temporal3"]
    alt=min((k for k in grouped if ARMS[k].bits==3),key=lambda k:options[k]["nll_delta"])
    rate_comparisons={"three":alt}
    arms+=[alt,ordinary[alt]]
    if "fitpredict4" in grouped:
        arms+=["fitpredict4","fit4"];rate_comparisons["four"]="fitpredict4"
    arms=list(dict.fromkeys(arms))
    sd=options[choice]["influence_sd"]
    required=(sd*(NormalDist().inv_cdf(.975)+NormalDist().inv_cdf(.8))/(MARGIN-ALT))**2
    n=max(96,8*math.ceil(1.2*required/8))
    return dict(primary=choice,ordinary=ordinary[choice],rate_secondaries=rate_comparisons,n=n,arms=arms,configs={k:asdict(ARMS[k]) for k in arms},
                variance_model="normal planning on per-article token-weighted influence values; 20% sample-size allowance",
                planning_alternative=ALT,false_positive_per_model=.025,desired_power=.8,
                planning_n_before_inflation=required,development=options,
                addressable_packet_width=width,
                dev_files={f.name:filehash(f) for f in sorted(dest.glob("batch*.json"))})

def freeze():
    plan=dict(protocol=filehash(HERE/"PROTOCOL.md"),scorer=digest(),selection_implementation=filehash(HERE/"plan_quality.py"),
              rate_secondaries_protocol=filehash(HERE/"RATE_SECONDARIES.md"),quality_control_addendum=filehash(HERE/"HISTORICAL_CONTROL.md"),control_implementation=filehash(HERE/"historical_control.py"),
              prior_seal=filehash(ROOT/"phase5/sha256.json"),dev_source=filehash(ROOT/"phase4/results/dev.json"),
              margin=MARGIN,models={m:design(m) for m in MODELS})
    locked(P/"freeze.json",plan)
    print({m:(p["primary"],p["n"]) for m,p in plan["models"].items()})
def sample():
    from documents4 import articles
    import pyarrow.parquet as pq
    freeze_digest=filehash(P/"freeze.json");plan=read(P/"freeze.json")
    assert plan["selection_implementation"]==filehash(HERE/"plan_quality.py")
    used=set()
    for fn in ("validation.parquet","test.parquet"):
        used.update(articles(pq.read_table(CACHE4/fn)["text"].to_pylist()))
    sources=[ROOT/f"phase4/results/{split}.json" for split in ("fit","dev","select","confirm")]+[ROOT/"phase5/inputs/validation.json"]
    for f in sources:used.update(v["cluster"] for v in read(f)["items"])
    train=CACHE4/"phase4-wiki-train.parquet";sha=filehash(train)
    assert sha==read(sources[0])["source_sha256"]
    docs=articles(pq.read_table(train)["text"].to_pylist())
    names=sorted(n for n,t in docs.items() if n not in used and len(t)>=1500)
    max_n=max(p["n"] for p in plan["models"].values());assert max_n<=len(names)
    rng=np.random.default_rng(61047)
    tokenizer=AutoTokenizer.from_pretrained(CACHE4,local_files_only=True)
    items=[]
    for idx in rng.permutation(len(names))[:max_n]:
        name=names[idx];s=docs[name]
        enc=tokenizer(s,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
        j=int(rng.integers(len(enc["input_ids"])-63))
        lo,hi=enc["offset_mapping"][j][0],enc["offset_mapping"][j+63][1]
        items.append(dict(id=f"p6-{idx}-{j}",cluster=name,offset=j,ids=enc["input_ids"][j:j+64],text=s[lo:hi]))
    for m,p in plan["models"].items():
        locked(paths(m,"confirmation")[1],dict(seed=61047,freeze=freeze_digest,source_sha256=sha,
                 exclusions={str(f.relative_to(ROOT)):filehash(f) for f in sources},excluded_title_count=len(used),
                 eligible_title_count=len(names),items=items[:p["n"]]))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("command",choices=["freeze","sample"]);a=ap.parse_args()
    if a.command=="freeze":freeze()
    else:sample()
