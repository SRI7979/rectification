"""Rebuild the independent-document test and byte/accounting checks from the actual scored records."""
import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist
import numpy as np
from plan_quality import ARMS,CACHE4,HERE,ROOT,MODELS,P,MARGIN,design,filehash,paths,read,parts4,asdict
from historical_control import study
from run_quality import digest,model_docs,save

def equal(x,y,rel=2e-11,abs_=2e-8):
    if not math.isclose(float(x),float(y),rel_tol=rel,abs_tol=abs_):raise ValueError((x,y))
def archive(model):
    # Use the original checkpoint-specific development records for the same batch composition.
    pairs=[("native",ROOT/"phase5/algorithms/results"/model/"dev"/"batch00")]
    if model=="olmoe":pairs+=[(k,ROOT/"phase4/results/dev") for k in ("ordinary3","temporal3")]
    detail=[]
    for name,d in pairs:
        source=d/(ARMS[name].key+".json")
        frozen=read(source)["items"];rows=read(paths(model,"dev")[0]/("batch000-"+name+".json"))["rows"]
        assert len(frozen)==len(rows)==12
        for a,b in zip(frozen,rows):
            assert a["id"]==b["id"]
            for old,new in (("nll_sum","nll_sum"),("tokens","n"),("correct","correct"),("logit_sse","logit_sse"),
                            ("n_logits","logits"),("max_logit","max_abs"),("route_changed","route_changed"),("route_total","routes")):
                equal(a[old],b[new])
        detail.append(dict(model=model,name=name,article_records=len(rows),historical=filehash(source)))
    return detail
def recompute(model):
    frozen=read(P/"freeze.json");plan=frozen["models"][model];assert plan==design(model)
    assert frozen["scorer"]==digest() and frozen["prior_seal"]==filehash(ROOT/"phase5/sha256.json")
    assert frozen["selection_implementation"]==filehash(HERE/"plan_quality.py") and frozen["control_implementation"]==filehash(HERE/"historical_control.py")
    assert frozen["quality_control_addendum"]==filehash(HERE/"HISTORICAL_CONTROL.md")
    assert frozen["rate_secondaries_protocol"]==filehash(HERE/"RATE_SECONDARIES.md")
    manifest=paths(model,"confirmation")[1];src=read(manifest);docs=src["items"]
    assert len(docs)==len({d["cluster"] for d in docs})==plan["n"] and src["freeze"]==filehash(P/"freeze.json")
    from documents4 import articles
    from pyarrow.parquet import read_table
    past=set()
    for fn in ("validation.parquet","test.parquet"):past.update(articles(read_table(CACHE4/fn)["text"].to_pylist()))
    for fn,dig in src["exclusions"].items():
        assert filehash(ROOT/fn)==dig;past.update(r["cluster"] for r in read(ROOT/fn)["items"])
    assert not {d["cluster"] for d in docs}&past
    corp=CACHE4/"phase4-wiki-train.parquet";assert filehash(corp)==src["source_sha256"]
    all_docs=articles(read_table(corp)["text"].to_pylist())
    available=sorted(k for k,v in all_docs.items() if k not in past and len(v)>=1500)
    assert len(available)==src["eligible_title_count"] and len(past)==src["excluded_title_count"]
    rng=np.random.default_rng(61047);order=rng.permutation(len(available))[:len(docs)]
    tok=study.AutoTokenizer.from_pretrained(CACHE4,local_files_only=True)
    for d,i in zip(docs,order):
        title=available[i];text=all_docs[title]
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
        j=int(rng.integers(len(enc["input_ids"])-63))
        assert d["id"]==f"p6-{i}-{j}" and d["cluster"]==title and d["ids"]==enc["input_ids"][j:j+64]
        assert d["text"]==text[enc["offset_mapping"][j][0]:enc["offset_mapping"][j+63][1]]
    tokenized=model_docs(model,manifest);out=paths(model,"confirmation")[0]
    width,layers,vocab=(2048,16,50304) if model=="olmoe" else (1024,24,49152)
    conf=read(P/model/"confirmation_summary.json")
    assert conf["analysis_sha256"]==filehash(HERE/"results_quality.py")
    name=plan["primary"];col={}
    assert set(conf["absolute"])==set(plan["arms"])==set(conf["paired"])
    for arm in plan["arms"]:
        fs=sorted(out.glob(f"batch*-{arm}.json"))
        assert len(fs)==len(docs)//8
        data=[]
        for i,f in enumerate(fs):
            obj=read(f);a=ARMS[arm]
            assert obj["arm"]==asdict(a) and obj["inputs_sha256"]==filehash(manifest) and obj["implementation"]==digest()
            assert [d["id"] for d in obj["rows"]]==[d["id"] for d in docs[i*8:i*8+8]]
            assert obj["state_bytes"]==obj["padded_positions"]*conf["absolute"][arm]["ledger_aggregate_bytes_per_padded_position"]
            assert obj["batch_sha256"]==__import__("hashlib").sha256(json.dumps(tokenized[i*8:i*8+8],sort_keys=True).encode()).hexdigest()
            data.extend(obj["rows"])
        col[arm]=data
        for r,doc in zip(data,tokenized):
            assert r["n"]==len(doc["ids"])-1 and r["logits"]==r["n"]*vocab and r["routes"]==(r["n"]+1)*layers
            if arm=="native":
                assert r["route_changed"]==r["logit_sse"]==0;continue
            c=r["cost"];assert c["endpoint_disagreement_sse"]==0
            parts=parts4(ARMS[arm],width)
            assert [c[k] for k in ("payload","scales","header")]==[c["remote"]*sz for sz in parts]
            assert c["encoded_bytes"]==sum(parts)*c["remote"]
            slots=(c["base_dispatch"]-c["remote"]*(2*width+16))/3
            assert slots==int(slots) and c["remote"]<=slots<=8*c["remote"]
        n=sum(r["n"] for r in data)
        absolute=conf["absolute"][arm]
        equal(absolute["nll"]["point"],sum(r["nll_sum"] for r in data)/n)
        assert absolute["targets"]==n and absolute["return_bytes"]==sum(r.get("cost",{}).get("encoded_bytes",0) for r in data)
        experts=64 if model=="olmoe" else 32
        charged=2*layers*(2*32*width+experts*32*32+experts*width) if ARMS[arm].prediction else 0
        assert absolute["replicated_predictor_bytes_per_rank"]==charged
        if arm!="native":
            dp=sum(r["cost"]["base_dispatch"] for r in data)
            raw=sum(r["cost"]["remote"] for r in data)*(16+2*width)
            ret=absolute["return_bytes"]
            assert raw==absolute["same_route_bf16_return_bytes"] and dp+raw==absolute["same_route_bf16_dispatch_plus_return_bytes"]
            equal(absolute["return_fraction_saved_vs_same_route_bf16"],(raw-ret)/raw)
            equal(absolute["both_legs_fraction_saved_vs_same_route_bf16"],(raw-ret)/(dp+raw))
    # Independent inverse-t integration with the integer-df cos recurrence under t=sqrt(df)*tan(theta).
    rows=col[name];native=col["native"];weights=np.array([r["n"] for r in rows])
    dx=np.array([r["nll_sum"]-b["nll_sum"] for r,b in zip(rows,native)])
    effect=dx.sum()/weights.sum();sd=np.std(dx-weights*effect,ddof=1)/weights.mean()
    df=len(rows)-1
    def integral(th,p):
        a,b=th,math.sin(th)
        if p<2:return (a,b)[p]
        for k in range(2,p+1):a,b=b,math.sin(th)*math.cos(th)**(k-1)/k+(k-1)/k*a
        return b
    def critical(level):
        lo,hi=0.,10.
        for _ in range(50):
            mid=(lo+hi)/2;th=math.atan(mid/math.sqrt(df))
            if .5+.5*integral(th,df-1)/integral(math.pi/2,df-1)<level:lo=mid
            else:hi=mid
        return (lo+hi)/2
    upper=effect+critical(.975)*sd/math.sqrt(len(rows))
    equal(conf["primary"]["nll_delta"],effect);equal(conf["primary"]["upper"],upper)
    ids=np.random.default_rng(61048).integers(0,len(rows),size=(20000,len(rows)),dtype=np.int32)
    bp=np.percentile(dx[ids].sum(1)/weights[ids].sum(1),97.5)
    equal(conf["primary"]["bootstrap_upper"],bp)
    assert conf["primary"]["qualified"]==bool(max(upper,bp)<MARGIN)
    for rate,k in plan["rate_secondaries"].items():
        sh=conf["rate_family"][rate]
        delta=np.array([r["nll_sum"]-b["nll_sum"] for r,b in zip(col[k],native)])
        mu=delta.sum()/weights.sum();se=(delta-weights*mu).std(ddof=1)/weights.mean()/math.sqrt(len(delta))
        threshold=mu+critical(.9875)*se
        bu=np.percentile(delta[ids].sum(1)/weights[ids].sum(1),98.75)
        equal(sh["excess"],mu);equal(sh["upper_t"],threshold);equal(sh["upper_bootstrap"],bu)
        assert sh["passed"]==bool(max(threshold,bu)<MARGIN)
    return dict(articles=len(rows),scored_arm_article_pairs=sum(map(len,col.values())),targets_per_arm=int(weights.sum()),
                native_control=archive(model),all_checks_passed=True,primary=name,upper=upper,bootstrap_upper=bp,
                confirm_manifest=filehash(manifest),freeze=filehash(P/"freeze.json"))
if __name__=="__main__":
    save(P/"quality_audit.json",{m:recompute(m) for m in MODELS})
