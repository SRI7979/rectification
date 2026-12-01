"""Predeclared paired article analysis and development-only candidate selection."""
from pathlib import Path
import argparse
import numpy as np
from base import ROOT,P4,HERE,OUT,read,save,locked,filehash
from fit import weightpath
from live5 import development,fromspec,spec,arm,extra
from study4 import native,fitted,rotated,dual

def label(a):
    if a.method=="native":return "native"
    if not a.prediction:return {"offset":"fitted","lloyd":"rotated"}[a.codec]+("_dual" if a.method=="echo" else "")
    return a.prediction+"_"+a.policy+("_single" if a.method=="single" else "")
def get(model,split,a,strict=True):
    records=[];files=[];base=OUT/model/split
    for d in sorted(base.glob("batch*")):
        p=d/(a.key+".json")
        if not p.is_file():continue
        run=read(p);records+=run["items"];files.append(run)
    if strict:
        expected=read(base/"plan.json")["article_ids"]
        assert [x["id"] for x in records]==expected and len({x["cluster"] for x in records})==len(expected),(a.key,len(records))
    return records,files
def costs(article):
    v=article.get("cost",{})
    if "layers" in article:v={k:sum(vals) for k,vals in article["layers"].items()}
    return v
def reduce(model,split,a):
    rows,runs=get(model,split,a);n=sum(x["tokens"] for x in rows);s=sum(x["nll_sum"] for x in rows)
    metrics=dict(documents=len(rows),targets=n,nll=s/n,perplexity=float(np.exp(s/n)),accuracy=sum(x["correct"] for x in rows)/n,
      logit_rmse=(sum(x["logit_sse"] for x in rows)/sum(x["n_logits"] for x in rows))**.5,
      max_logit=max(x["max_logit"] for x in rows),routing_changed=sum(x["route_changed"] for x in rows)/sum(x["route_total"] for x in rows),
      expert_slot_missing=sum(x["missing_experts"] for x in rows)/(8*sum(x["route_total"] for x in rows)),
      state_bytes_per_padded_position=runs[0]["persistent_state_bytes"]/runs[0]["padded_positions"])
    agg=[costs(x) for x in rows]
    if a.method!="native":
        val=lambda k:sum(x.get(k,0.) for x in agg)
        cnt=val("remote")
        metrics.update(packet_bytes=val("encoded_bytes")/cnt,remote_messages=int(cnt),return_bytes=int(val("encoded_bytes")),
                       ledger_update_bytes=int(val("state_traffic")))
        if "base_dispatch" in agg[0]:
            width=2048 if model=="olmoe" else 1024
            base=cnt*(2*width+16);disp=val("base_dispatch");ret=val("encoded_bytes")
            metrics.update(dispatch_bytes=int(disp),return_plus_dispatch_bytes=int(ret+disp),
                           return_saving=1-ret/base,total_saving=1-(ret+disp)/(base+disp))
        if a.prediction:
            metrics.update(prediction_use=val("predicted")/cnt,half=val("half")/cnt,
                           max_endpoint_difference=max(x["endpoint_max"] for x in agg))
        if "predictor_macs_two_endpoints" in agg[0]:
            metrics.update(predictor_macs_two_endpoints=int(val("predictor_macs_two_endpoints")),
                unshared_parameter_values_read=int(val("unshared_parameter_values_read")))
        if val("source_sse"):metrics["return_relative_l2"]=(val("direct_sse")/val("source_sse"))**.5
    return metrics
def delta(model,split,a,b):
    left,_=get(model,split,a);right,_=get(model,split,b)
    assert [(x["id"],x["tokens"]) for x in left]==[(x["id"],x["tokens"]) for x in right]
    idx=np.random.default_rng(51024).integers(len(left),size=(16000,len(left)))
    dif={}
    for name,field,den,transform in [("nll","nll_sum","tokens","identity"),("accuracy","correct","tokens","identity"),
            ("routing_changed","route_changed","route_total","identity"),("logit_rmse","logit_sse","n_logits","sqrt")]:
        la=np.array([x[field] for x in left]);ra=np.array([x[field] for x in right]);n=np.array([x[den] for x in left])
        def f(x):return np.sqrt(x) if transform=="sqrt" else x
        a1=f(la.sum()/n.sum());a2=f(ra.sum()/n.sum())
        vals=f(la[idx].sum(1)/n[idx].sum(1))-f(ra[idx].sum(1)/n[idx].sum(1))
        dif[name]=dict(point=float(a1-a2),lower=float(np.percentile(vals,2.5)),upper=float(np.percentile(vals,97.5)))
    return dif
def select(model):
    arms=development(model);stats={label(a):reduce(model,"dev",a) for a in arms};nll=lambda a:stats[label(a)]["nll"]
    rank=lambda a:{"shared8":8,"shared16":16,"int8":32,"latent":32}[a.prediction]
    cache=read(OUT/(model+"_fit.json"))
    def nbytes(name):return sum(z["bytes"][name] for z in cache["layers"])
    candidates=[arm(n) for n in ("shared8","shared16","int8")] # Reduced latent retains MACs and stored parameter bytes.
    full=arm("shared32");eligible=[a for a in candidates if nll(a)<=nll(full)+.025]
    best=min([nll(a) for a in eligible],default=float("inf"))
    winner=min((a for a in eligible if nll(a)<=best+.01),key=lambda a:(rank(a),nbytes(a.prediction)),default=None)
    confirm=[native,fitted,rotated,dual(rotated),full,arm("shared32","on",True)]
    reason={}
    for pname in (["shared32"] if model=="olmoe" else ["shared32","mean"]):
        variants=[arm(pname,p) for p in ["energy","static",*extra(model,pname)]]
        gate=min(variants,key=nll);gain=nll(arm(pname))-nll(gate)
        reason[pname]=dict(dev_best=label(gate),gain=gain,admitted=gain>=.01)
        if gain>=.01:
            confirm.extend([arm(pname),gate,arm(pname,"static"),arm(pname,"random")])
    single_gain=nll(arm("shared32","on",True))-nll(arm("shared32","energy",True))
    if single_gain>=.01:confirm.append(arm("shared32","energy",True))
    if winner:confirm.append(winner)
    confirm=list(dict.fromkeys(confirm))
    return confirm,dict(metrics=stats,simplification=label(winner) if winner else None,
        eligible=[label(a) for a in eligible],gates=reason,single_history_energy_gain=single_gain,
        run_hashes={str((OUT/model/"dev"/"batch00"/(a.key+".json")).relative_to(HERE)):filehash(OUT/model/"dev"/"batch00"/(a.key+".json")) for a in arms})
def freeze():
    arms={};reason={}
    for model in ("olmoe","granite"):
        choices,why=select(model);arms[model]=[spec(a) for a in choices];reason[model]=why
    sources={n:filehash(HERE/n) for n in ("PROTOCOL.md","base.py","fit.py","screen.py","predict.py","live5.py","analyze.py")}
    cal={str(p.relative_to(HERE)):filehash(p) for m in arms for p in [OUT/(m+"_cal.json"),OUT/(m+"_screen_summary.json"),OUT/(m+"_fit.json")]}
    for m in arms:
        fits=read(OUT/(m+"_fit.json"))
        for name,hashes in fits["weights"].items():
            for layer,dig in enumerate(hashes):assert filehash(weightpath(m,name,layer))==dig
    locked(HERE/"freeze.json",dict(arms=arms,selection=reason,source_sha256=sources,calibration_sha256=cal,
         development_sha256=filehash(P4/"results/dev.json"),fit_sha256=filehash(P4/"results/fit.json"),
         estimand="token-weighted NLL/accuracy; article-cluster bootstrap, 16k draws/seed51024, unadjusted 95%; intervals across new articles only",
         natural_contrasts="validated simplification and gates vs full shared32, strong rotated, rotated dual; gated mean vs mean on/off/random/static and strongest shared32; primary frozen single vs rotated dual"))
def summarize(split):
    for model in ("olmoe","granite"):
        arms=development(model) if split=="dev" else list(map(fromspec,read(HERE/"freeze.json")["arms"][model]))
        results={label(a):reduce(model,split,a) for a in arms}
        contrasts={}
        comparisons=[(a,b) for a in arms for b in arms if a!=b and (label(b) in ("fitted","rotated","rotated_dual","shared32_on","shared32_on_single") or a.prediction and a.prediction==b.prediction)]
        for a,b in comparisons:contrasts[label(a)+" minus "+label(b)]=delta(model,split,a,b)
        save(OUT/(model+"_"+split+"_summary.json"),dict(metrics=results,paired=contrasts));print(model,split,{k:round(v["nll"],5) for k,v in results.items()})
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=["freeze","dev","validation"]);a=p.parse_args()
    if a.action=="freeze":freeze()
    else:summarize(a.action)
