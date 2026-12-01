"""Rebuild per-arm and paired results directly from the frozen run records."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np
from method import Arm

def read(p):return json.loads(p.read_text())

def write(path,rows):
    if not rows:return
    cols=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)


def aggregate(docs):
    items=[v for d in docs for v in d["items"]]
    def total(k):return sum(x[k] for x in items)
    def transmission(k):return sum(sum(x.get("layers",{}).get(k,[])) for x in items)
    arm=Arm(**docs[0]["arm"])
    bits=arm.bits
    tokens=total("tokens");remote=transmission("remote");local=transmission("local")
    payload=transmission("payload");scales=transmission("scales");header=transmission("header")
    data=dict(items=len(items),clusters=len(set(x["cluster"] for x in items)),scored_tokens=tokens,
        mean_nll=total("nll_sum")/tokens,perplexity=math.exp(total("nll_sum")/tokens),
        next_token_accuracy=total("correct")/tokens,logit_rmse=math.sqrt(total("logit_sse")/total("n_logits")),
        max_abs_logit=max(x["max_logit"] for x in items),route_set_changed=total("route_changed")/total("route_total"),
        expert_replaced=total("missing_experts")/(8*total("route_total")),remote=int(remote),local=int(local),
        revisit_fraction=transmission("revisits")/remote if remote else None,
        payload_bytes=int(payload),scale_bytes_total=int(scales),header_bytes=int(header),
        total_bytes=int(payload+scales+header),bytes_per_target=(payload+scales+header)/tokens if remote else None,
        same_routes_savings=1-(payload+scales+header)/(remote*4112) if remote else None,
        peak_persistent_state_bytes=max(d["persistent_state_bytes"] for d in docs),
        state_bytes_per_allocated_token=max(d["persistent_state_bytes"]/d["padded_positions"] for d in docs),
        store_update_seconds=sum(d["store_update_seconds"] for d in docs),
        forward_seconds=sum(d["seconds"] for d in docs))
    if "task_correct" in items[0]:
        data.update(task_accuracy=total("task_correct")/len(items),task_nll=total("task_nll")/len(items))
    return data,items


def paired(left,right):
    other={x["id"]:x for x in right}
    clusters=defaultdict(list)
    for x in left:
        z=other[x["id"]]
        assert x["cluster"]==z["cluster"] and x["tokens"]==z["tokens"]
        clusters[x["cluster"]].append((x,z))
    keys=["tokens","nll_sum","correct","logit_sse","n_logits","route_changed","route_total"]
    if "task_correct" in left[0]:keys+=["task_correct","task_nll"]
    def totals(pairs,side):
        rows=[p[side] for p in pairs]
        return [len(rows)]+[sum(x[k] for x in rows) for k in keys]+[sum(sum(x.get("layers",{}).get(k,[]))
                for x in rows for k in ("payload","scales","header"))]
    sampled=np.random.default_rng(1604).integers(len(clusters),size=(10000,len(clusters)))
    def scores(side):
        a=np.array([totals(v,side) for v in clusters.values()])
        sample=np.r_[a.sum(0)[None,:],a[sampled].sum(1)].T
        count,t,nll,c,sse,nlog,ch,rt=sample[:8]
        stats=dict(nll=nll/t,ppl=np.exp(nll/t),accuracy=c/t,rmse=np.sqrt(sse/nlog),route_change=ch/rt,
                   bytes_per_target=sample[-1]/t)
        if "task_correct" in keys:stats.update(task_accuracy=sample[8]/count,task_nll=sample[9]/count)
        return stats
    a,b=scores(0),scores(1);row={}
    for key in a:
        diff=a[key]-b[key]
        lo,hi=np.quantile(diff[1:],[.025,.975])
        row.update({f"delta_{key}":diff[0],f"{key}_lo":lo,f"{key}_hi":hi})
    return row


def mechanism(items,plain):
    def rank(a):
        order=np.argsort(a);values=np.array(a)[order]
        ranks=np.empty(len(values));unique,start,count=np.unique(values,return_counts=True,return_index=True)
        ranks[order]=np.repeat(start+(count-1)/2,count)
        return ranks
    p={x["id"]:x for x in plain}
    gain=[(p[x["id"]]["nll_sum"]-x["nll_sum"])/x["tokens"] for x in items]
    rows=[]
    for i in range(16):
        visits=[];backlog=[];changes=[];shifts=[]
        for x in items:
            l=x["layers"]; sends=l["remote"][i]
            visits.append(l["revisits"][i]/sends)
            pairs=sum(l["remote"][:i+1])-sum(l["revisits"][:i+1])
            backlog.append(math.sqrt(max(l["outstanding_sse"][i],0)/(2048*pairs)))
            changes.append(x["layer_changed"][i]/(x["tokens"]+1))
            shifts.append(math.sqrt(l["correction_sse"][i]/(2048*sends)))
        def rho(v):return float(np.corrcoef(rank(gain),rank(v))[0,1]) if np.ptp(v)>0 and np.ptp(gain)>0 else None
        rows.append(dict(layer=i,revisit_fraction=np.mean(visits),outstanding_rms=np.mean(backlog),
                         correction_rms=np.mean(shifts),changed_sets=np.mean(changes),
                         revisit_vs_final_benefit_spearman=rho(visits),outstanding_vs_final_benefit_spearman=rho(backlog)))
    return rows


def main(root):
    lock=read(root/"freeze.json");configs=lock["selection"]
    metrics=[];contrasts=[];layers=[]
    for split in ("dev","wiki","lambada","arc"):
        path=root/split;bins=defaultdict(list)
        for p in sorted(path.glob("*.json" if split=="dev" else "batch*/*.json")):
            d=read(p);bins[Arm(**d["arm"]).key].append(d)
        ag={};entries={}
        for k,docs in bins.items():
            row,items=aggregate(docs);ag[k]=row;entries[k]=items
            roles=[f"{b}/{name}" for b,s in configs.items() for name,arm in s["roles"].items() if Arm(**arm).key==k]
            metrics.append(dict(split=split,key=k,roles=" ".join(roles),**docs[0]["arm"],**row))
        for b,s in configs.items():
            r={name:Arm(**arm).key for name,arm in s["roles"].items()}
            if r["rect"] not in entries:continue
            for a,z in [("rect","matched_plain"),("rect","best_plain"),("rect","echo"),("rect","pilot"),
                        ("rect","same_fp32"),("pilot","pilot_plain"),("echo","echo_plain")]:
                if r[a] in entries and r[z] in entries:
                    contrasts.append(dict(split=split,bits=b,left=a,right=z,**paired(entries[r[a]],entries[r[z]])))
            if r["matched_plain"] in entries:
                layers.extend(dict(split=split,bits=b,**v) for v in mechanism(entries[r["rect"]],entries[r["matched_plain"]]))
    write(root/"summary.csv",metrics);write(root/"paired.csv",contrasts);write(root/"mechanism.csv",layers)

if __name__=="__main__":main(Path(sys.argv[1]))
