"""Same-panel descriptive contrasts and total-byte frontiers on completed WP1 cohorts."""
import argparse
import json
import math
from pathlib import Path
import struct

import numpy as np
from model import HERE,METHODS,ROOT,shared,bytes_per_return
from run import BATCH,DESIGN,digest

TARGET="fp8_fp8"
FAMILY=[("ordinary",False,False),("cr",False,True),("pred",True,False),("pred_cr",True,True)]
COLORS={"ordinary":"#5b677a","cr":"#15865f","pred":"#c57514","pred_cr":"#704ca1"}
LABELS={"ordinary":"Ordinary","cr":"Temporal","pred":"Prediction","pred_cr":"Prediction + temporal"}

def audited_records(model):
    panel=shared.read(DESIGN/"panel.json")["items"]
    locked=shared.filehash(DESIGN/"freeze.json")
    records={}
    for i,p in enumerate(sorted((HERE/"results"/model).glob("batch*.json"))):
        b=shared.read(p)
        assert b["batch"]==i and p.name==f"batch{i:05}.json" and b["model"]==model and b["freeze_sha256"]==locked
        assert b["methods"]=={k:METHODS[k].spec() for k in b["arms"]}
        assert all(shared.filehash(ROOT/name)==h for name,h in b["sources"].items())
        docs=[dict(id=d["id"],cluster=d["cluster"],ids=d["ids"] if model=="olmoe" else d["granite_ids"]) for d in panel[BATCH*i:BATCH*(i+1)]]
        assert digest(docs)==b["input_sha256"]
        for k,rows in b["arms"].items():
            assert len(rows)==len(docs)
            width=2048 if model=="olmoe" else 1024
            layers=16 if model=="olmoe" else 24
            for d,r in zip(docs,rows):
                n=len(d["ids"])-1
                assert r["id"]==d["id"] and r["cluster"]==d["cluster"] and r["tokens"]==n
                assert np.isfinite([r["nll_sum"],r["logit_sse"],r["max_abs"]]).all()
                assert r["nlogits"]==n*(50304 if model=="olmoe" else 49152) and r["routes"]==(n+1)*layers
                assert 0<=r["correct"]<=n and 0<=r["route_changed"]<=r["routes"]
                fields=r["layers"];m=r["messages"];slots=r["remote_expert_slots"]
                assert all(len(v)==layers for v in fields.values())
                assert not any(fields["mismatch_sse"])
                for f in ("dispatch_bytes","return_bytes","messages"):assert r[f]==sum(fields[f])
                assert r["return_bytes"]==sum(bytes_per_return(METHODS[k],width))*m
                dispatch=16+(2*width if k=="bf16_grouped" else width+2*(width//128))
                assert r["dispatch_bytes"]==m*dispatch+3*slots and m<=slots<=8*m
            records.setdefault(k,[]).extend(rows)
    assert set(records)==set(METHODS)
    return records

def interval(point):return [float(point[0]),*np.quantile(point[1:],[.025,.975]).tolist()]

def memory(model,records):
    from common import Store
    width,layers=(2048,16) if model=="olmoe" else (1024,24)
    per_position=7*(width+2*(width//64))
    test=Store("q8",3,8,width)
    assert test.nbytes==per_position*3
    predictor_dir=ROOT/"phase4"/("prediction_results" if model=="olmoe" else "granite_results")/"models/shared32"
    param_size=0
    for layer in range(layers):
        with (predictor_dir/f"{layer:02}.safetensors").open("rb") as f:
            header=json.loads(f.read(struct.unpack("<Q",f.read(8))[0]))
        assert set(header)=={"U","V","C","b"}
        for field in header.values():
            assert field["dtype"]=="BF16"
            start,stop=field["data_offsets"]
            assert stop-start==2*math.prod(field["shape"])
            param_size+=stop-start
    results={}
    for k,rows in records.items():
        assert len(rows)%BATCH==0
        positions=[BATCH*8*math.ceil(max(r["tokens"]+1 for r in rows[j:j+BATCH])/8)
                   for j in range(0,len(rows),BATCH)]
        results[k]=dict(peak_padded_positions=max(positions),history_bytes_per_position=per_position if METHODS[k].feedback else 0,
                        peak_q8_state_B=max(positions)*per_position if METHODS[k].feedback else 0,
                        static_bf16_predictor_B_per_replica=param_size if METHODS[k].prediction else 0)
    return dict(width=width,three_position_test_nbytes=test.nbytes,includes_padded_positions=True,by_arm=results)

def summarize(records,model,n):
    rows={k:v[:n] for k,v in records.items()}
    rng=np.random.default_rng(71511)
    ix=rng.integers(n,size=(10000,n))
    def sums(a):
        return np.r_[a.sum(),a[ix].sum(1)]
    res={};nll={};wire={}
    for k,rr in rows.items():
        assert len(rr)==n and [r["id"] for r in rr]==[r["id"] for r in rows[TARGET]]
        data=lambda key:sums(np.asarray([r[key] for r in rr],dtype=float))
        count=data("tokens");x=data("nll_sum")/count;rate=(data("dispatch_bytes")+data("return_bytes"))/count/1024
        nll[k]=x;wire[k]=rate
        res[k]=dict(ppl=interval(np.exp(x)),accuracy=interval(data("correct")/count),
            total_kib=interval(rate),dispatch_kib=float(data("dispatch_bytes")[0]/count[0]/1024),
            return_kib=float(data("return_bytes")[0]/count[0]/1024),changed_routing=interval(data("route_changed")/data("routes")),
            rmse=interval(np.sqrt(data("logit_sse")/data("nlogits"))))
    for k in rows:
        res[k].update(excess_nll_vs_fp8=interval(nll[k]-nll[TARGET]),ratio_bytes_vs_fp8=interval(wire[k]/wire[TARGET]),
                      relative_ppl_vs_fp8=interval(np.exp(nll[k]-nll[TARGET])))
    factorial={}
    for bits in (3,4):
        ordinary,feedback,pred,both=[nll[f"fp8_{k}{bits}"] for k,_,_ in FAMILY]
        factorial[bits]=dict(pred_without_history=interval(pred-ordinary),history_without_pred=interval(feedback-ordinary),
                             history_with_pred=interval(both-pred),pred_with_history=interval(both-feedback),
                             both_minus_ordinary=interval(both-ordinary),
                             interaction=interval((both-pred)-(feedback-ordinary)))
    points={k:(r["total_kib"][0],r["ppl"][0]) for k,r in res.items()}
    frontier=sorted([k for k,(x,y) in points.items() if not any(u<=x and v<=y and (u<x or v<y) for u,v in points.values())],key=lambda k:points[k][0])
    return dict(model=model,n=n,targets=sum(x["tokens"] for x in rows[TARGET]),methods=res,factorial=factorial,point_frontier=frontier)


def plots(studies,filename="frontier.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12.2,4.8),constrained_layout=True)
    for ax,(m,st) in zip(axes,studies.items()):
        rows=st["methods"]
        for k,r in rows.items():
            marker="o";color="#333333";label=k
            if k=="bf16_grouped":
                marker="s";label="Grouped BF16"
            elif k=="fp8_fp8":
                marker="D";label="Joint FP8";color="#aa3140"
            else:
                key=k[4:-1];marker="v" if k[-1]=="3" else "^";color=COLORS[key];label=f"{LABELS[key]} {k[-1]}b"
            x,lo,hi=r["total_kib"];y,lower,upper=[(v-1)*100 for v in r["relative_ppl_vs_fp8"]]
            ax.errorbar(x,y,xerr=[[max(0,x-lo)],[max(0,hi-x)]],yerr=[[max(0,y-lower)],[max(0,upper-y)]],color=color,
                        fmt=marker,markersize=6,capsize=2,alpha=.87,label=label)
        line=[rows[k] for k in st["point_frontier"]]
        ax.plot([r["total_kib"][0] for r in line],[(r["relative_ppl_vs_fp8"][0]-1)*100 for r in line],color="0.45",ls=":",lw=.9)
        ax.axvline(.8*rows[TARGET]["total_kib"][0],lw=.9,color="#444",ls="--")
        ax.axhline(.5,lw=.9,color="#444",ls="--");ax.grid(alpha=.15)
        ax.set(title=f"{'OLMoE' if m=='olmoe' else 'Granite'} · {st['n']} articles",xlabel="Dispatch + return (KiB / scored token)")
    axes[0].set_ylabel("Excess perplexity vs joint FP8 (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncols=5,fontsize=8)
    fig.savefig(HERE/"results"/filename,dpi=170)
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--look",required=True,type=int)
    a=p.parse_args()
    decision_path=DESIGN/"looks"/f"look{a.look:05}.json"
    decision=shared.read(decision_path)
    assert decision["stop"] or decision["all_final"]
    all_records={m:audited_records(m) for m in ["olmoe","granite"]}
    common=min(len(v) for rec in all_records.values() for v in rec.values())
    assert common>=64
    studies={m:summarize(rec,m,64) for m,rec in all_records.items()}
    shared.write(HERE/"results"/"descriptive.json",dict(scope="first 64 articles, pointwise descriptive paired bootstrap",
              nominal=.95,draws=10000,seed=71511,decision_sha256=shared.filehash(decision_path),studies=studies,
              persistent_capacity={m:memory(m,rs) for m,rs in all_records.items()}))
    plots(studies)
    if common>64:
        more={m:summarize(rec,m,common) for m,rec in all_records.items()}
        shared.write(HERE/"results"/"all_common.json",dict(scope="largest common consecutive prefix",studies=more))
        plots(more,"all_common.png")
