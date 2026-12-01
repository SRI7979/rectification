"""Derive at most six fixed precision/prediction schedules from a development screen."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/"results"
MODELS={"olmoe":16,"granite":24}
MODES=("ordinary_fit","predict_fit","ordinary_fixed","predict_fixed")


def read(p):
    return json.loads(p.read_text())


def write(p,obj):
    text=json.dumps(obj,indent=2,allow_nan=False)+"\n"
    if p.exists():
        if read(p)!=obj:raise RuntimeError(f"Refusing to change existing {p}")
        return
    p.with_suffix(".tmp").write_text(text);p.with_suffix(".tmp").replace(p)


def baseline(directory,model):
    paths=sorted(directory.glob("batch*.json"))
    if len(paths)!=3:raise ValueError(f"Need three complete four-title development files from {directory}")
    article_ids=[r["id"] for r in read(ROOT/"phase8/codec/dev/articles.json")["items"]]
    sums=defaultdict(Counter);seen=[]; armsets=[]
    for path in paths:
        data=read(path);ident=data["identity"]
        assert ident["stage"]=="dev" and ident["model"]==model and ident["batch_size"]==4
        seen.extend(ident["ids"]);armsets.append(set(data["arms"]))
        for name,rows in data["arms"].items():
            assert [r["id"] for r in rows]==ident["ids"]
            for r in rows:
                for k in ("nll_sum","tokens","dispatch_bytes","return_bytes"):sums[name][k]+=r[k]
    assert seen==article_ids and all(s==armsets[0] for s in armsets)
    stats={}
    for arm,v in sums.items():
        stats[arm]={"nll":v["nll_sum"]/v["tokens"],"bytes":v["dispatch_bytes"]+v["return_bytes"],**dict(v)}
    joint=["nv4_nv4","int4_int4","mx4_mx4"]
    def rank(name):return stats[name]["nll"],stats[name]["bytes"],name
    lowest=min(joint,key=rank)
    eligible=[a for a in joint if stats[a]["nll"]-stats["fp8_fp8"]["nll"]<=math.log(1.005)]
    return stats,min(eligible,key=rank) if eligible else "fp8_fp8",lowest.split("_")[0]


def qualify(layers,pred,max_fraction):
    change=[]
    for i,layer in enumerate(layers):
        a=layer["actions"]
        plain=a["fp8/fit4/off"]["distortion"]; test=a["fp8/fit4/"+pred]["distortion"]
        if plain>0 and test<=.8*plain:change.append((i,plain-test))
    change.sort(key=lambda x:(-x[1],x[0]))
    return sorted([i for i,diff in change[:math.floor(len(layers)*max_fraction)]])


def candidates(layers,dispatches,pred,mask):
    choices=[]
    for l,row in enumerate(layers):
        bycost={}
        for name,v in sorted(row["actions"].items()):
            d,r,p=name.split("/")
            if d not in dispatches or r not in {"fp8","fit4","rot3"}:continue
            if p!="off" and (p!=pred or l not in mask):continue
            b=v["bytes"]
            if b not in bycost or (v["distortion"],name)<(bycost[b][0],bycost[b][1]):
                bycost[b]=(v["distortion"],name)
        choices.append({n:dict(bytes=b,distortion=dist) for b,(dist,n) in bycost.items()})
    return choices


def greedy(choices,cap):
    get=lambda l,key:choices[l][key]
    slate=[min(a,key=lambda key:(a[key]["distortion"],a[key]["bytes"],key)) for a in choices]
    total=sum(get(l,v)["bytes"] for l,v in enumerate(slate))
    minbytes=sum(min(v["bytes"] for v in row.values()) for row in choices)
    if minbytes>cap:return None,{"cap":cap,"min_bytes":minbytes,"status":"infeasible"}
    while total>cap:
        best=None
        for l,old in enumerate(slate):
            cur=get(l,old)
            for name,v in choices[l].items():
                saved=cur["bytes"]-v["bytes"]
                if saved>0:
                    proposal=((v["distortion"]-cur["distortion"])/saved,l,name,saved)
                    if best is None or proposal<best:best=proposal
        if best is None:raise ValueError("No cheaper replacement in feasible search")
        _,l,name,saved=best;slate[l]=name;total-=saved
    while True:
        best=None
        for l,old in enumerate(slate):
            cur=get(l,old)
            for name,v in choices[l].items():
                extra=v["bytes"]-cur["bytes"];gain=cur["distortion"]-v["distortion"]
                if gain>0 and extra>0 and total+extra<=cap:
                    proposal=(-gain/extra,l,name,extra)
                    if best is None or proposal<best:best=proposal
        if best is None:break
        _,l,name,extra=best;slate[l]=name;total+=extra
    return slate,{"cap":cap,"min_bytes":minbytes,"bytes":total,"status":"feasible"}


def spec(action):
    d,r,p=action.split("/")
    return {"dispatch":d,"return":r,"pred":{"off":False,"shared":True,"route":"route"}[p],"feedback":False}


def describe(rows,slate):
    if slate is None:return {}
    acts=[r["actions"][n] for r,n in zip(rows,slate)]
    counts=Counter(slate)
    predrows=sum(r["dev"]["remote_groups"] for r,n in zip(rows,slate) if not n.endswith("/off"))
    slots=sum(r["dev"]["remote_slots"] for r,n in zip(rows,slate) if not n.endswith("/off"))
    return dict(distribution=dict(sorted(counts.items())),relative_distortion_sum=sum(a["distortion"] for a in acts),
                bytes=sum(a["bytes"] for a in acts),prediction_groups=predrows,predicted_slots=slots,
                prediction_layers=sum(not n.endswith("/off") for n in slate),layer_actions=slate)


def summary(rows):
    report={}
    for m in MODES:
        rec=[r["entropy"][m] for r in rows];ns=sum(v["symbols"] for v in rec)
        d={}
        for k in ["messages","symbols","dispatch","return_fitted_fixedwidth","rans_return","rans_total",
                  "fixedwidth_total","amortized_total","roundtrip_verified_symbols","return_error_sse","innovation_sse"]:
            d[k]=sum(v[k] for v in rec)
        for k in ["entropy_bits","fitted_crossentropy_bits"]:
            d[k]=sum(v[k]*v["symbols"] for v in rec)/ns
        d["rans_fraction_saved"]=1-d["rans_total"]/d["fixedwidth_total"]
        d["amortized_fraction_saved"]=1-d["amortized_total"]/d["fixedwidth_total"]
        d["fields"]={k:sum(v["return_fields"][k] for v in rec) for k in rec[0]["return_fields"]}
        d["conditional_relative_return_distortion"]=d["return_error_sse"]/d["innovation_sse"]
        if "fixed" in m:d["clipped_fraction"]=sum(v["fixed_clipped_coordinates"] for v in rec)/ns
        d["passes_packet_gate"]=d["rans_fraction_saved"]>=.1
        report[m]=d
    return report


def main(model,directory):
    depth=MODELS[model]
    rows=[read(OUT/model/f"layer{i:02}.json") for i in range(depth)]
    stats,primary,d4=baseline(directory,model)
    primary_action="/".join(primary.split("_"))+"/off"
    pbytes=sum(r["actions"][primary_action]["bytes"] for r in rows)
    allcosts={"eligible_reference_bytes":pbytes,"primary":primary,"fourbit_dispatch":d4,
        "development_baselines":stats,"entropy":summary(rows),"candidate":{},
        "original_remote_groups":sum(r["dev"]["remote_groups"] for r in rows),
        "original_remote_slots":sum(r["dev"]["remote_slots"] for r in rows)}
    shared=qualify(rows,"shared",.5);quarter=qualify(rows,"shared",.25);route=qualify(rows,"route",.5)
    allcosts["threshold_pass_ranked_masks"]={"S1":shared,"S2":quarter,"R1":route}
    baseline_methods=read(ROOT/f"phase8/codec/dev/{model}-baselines.json")
    algorithms={"bf16_grouped":baseline_methods["bf16_grouped"]}
    if allcosts["entropy"]["predict_fixed"]["passes_packet_gate"]:
        algorithms["E2"]=[{"dispatch":"fp8","return":"fixed4","pred":True,"feedback":False} for _ in rows]
    r1={}
    for n,cap,allowed,pred,mask in (
        ("A1",.89,("fp8",),"off",[]),("A2",.89,("fp8",d4),"off",[]),
        ("A3",.82,("fp8",d4),"off",[]),("S1",.89,("fp8",d4),"shared",shared),
        ("S2",None,("fp8",),"shared",quarter),("R1",.89,("fp8",d4),"route",route)):
        if n=="S2":
            slate=[f"fp8/fit4/{'shared' if k in mask else 'off'}" for k in range(depth)]
            det={"cap":None,"status":"registered_uniform_selective"}
        else:
            acts=candidates(rows,allowed,pred,mask);slate,det=greedy(acts,math.floor(pbytes*cap))
        det.update(describe(rows,slate))
        if slate is not None:
            specs=[spec(a) for a in slate]
            alias=next((k for k,s in {**baseline_methods,**algorithms}.items() if specs==s),None)
            if alias:det["alias"]=alias
            elif n=="R1":r1[n]=specs
            else:algorithms[n]=specs
        if n=="R1":det["activation"]="only if triggered by prospective latency gate"
        allcosts["candidate"][n]=det
    write(OUT/f"{model}_methods.json",algorithms)
    write(OUT/f"{model}_R1.json",{"bf16_grouped":baseline_methods["bf16_grouped"],**r1})
    write(OUT/f"{model}_development_design.json",allcosts)
    print(model,primary,d4,list(algorithms),{k:round(v["rans_fraction_saved"],4) for k,v in allcosts["entropy"].items()})


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("model",choices=tuple(MODELS));parser.add_argument("baselines",type=Path)
    a=parser.parse_args();main(a.model,a.baselines)
