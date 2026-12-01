"""Prespecified item-paired estimation and independent byte reconciliation."""
import csv
import math
from pathlib import Path
from collections import defaultdict
import numpy as np
from common import OUT,read,filehash
from codec import Arm,parts

def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def rows_for(split,arm):
    files=sorted((OUT/split).glob("batch*/"+arm.key+".json"))
    return [read(p) for p in files]
def vec(i):
    layer=i.get("layers",{})
    def total(key):return sum(layer.get(key,[]))
    return np.array([i["tokens"],i["nll_sum"],i["correct"],i["n_logits"],i["logit_sse"],
                     i["route_total"],i["route_changed"],i.get("task_correct",0),int("task_correct" in i),
                     total("encoded_bytes"),total("payload"),total("scales"),total("header"),total("remote"),
                     total("state_traffic"),total("encoder_s"),total("decoder_s"),total("revisits"),total("delay_sum")],
                    dtype=float)
def metrics(a):
    tok,loss,correct,nlog,sse,nroute,changed,task,nitem,wire,pay,scale,header,sends,state,enc,dec,revisit,delay=a.T
    return dict(nll=loss/tok,ppl=np.exp(loss/tok),accuracy=correct/tok,logit_rmse=np.sqrt(sse/nlog),
                route_change=changed/nroute,word_accuracy=np.divide(task,np.maximum(nitem,1)),
                wire_kib_target=wire/(1024*tok))
def summarize():
    lock=read(OUT/"freeze.json");assert read(OUT/"complete.json")["freeze_sha256"]==filehash(OUT/"freeze.json")
    roles={k:Arm(**v) for k,v in lock["roles"].items()}
    summary=[];paired=[]; intervals=[]
    for split in ("lambada","wiki"):
        inputs=read(OUT/(split+"_inputs.json"))["items"]
        clusters=sorted({i["cluster"] for i in inputs})
        draws=np.random.default_rng(31003).integers(0,len(clusters),(12000,len(clusters)))
        observed={};boot={}
        for a in set(roles.values()):
            forarm=rows_for(split,a)
            flat=[i for b in forarm for i in b["items"]]
            assert sorted(i["id"] for i in flat)==sorted(i["id"] for i in inputs)
            by=defaultdict(list)
            for i in flat:
                assert i["layer_changed"][0]==0
                if a.method!="native":
                    l=i["layers"];pc,sc,hc=parts(a)
                    for j,n in enumerate(l["remote"]):
                        assert l["encoded_bytes"][j]==n*(pc+sc+hc)
                        assert (l["payload"][j],l["scales"][j],l["header"][j])==(n*pc,n*sc,n*hc)
                by[i["cluster"]].append(vec(i))
            arr=np.stack([np.stack(by[k]).sum(0) for k in clusters])
            tot=arr.sum(0); m=metrics(tot);d=metrics(arr[draws].sum(1))
            if split=="wiki":m.pop("word_accuracy");d.pop("word_accuracy")
            if a.method=="native":m.pop("wire_kib_target");d.pop("wire_kib_target")
            observed[a]=m;boot[a]=d
            mem=max(x["persistent_state_bytes"] for x in forarm)
            summary.append(dict(split=split,roles="|".join(k for k,v in roles.items() if v==a),arm=a.key,
                targets=int(tot[0]),clusters=len(clusters),**{k:m.get(k,"") for k in
                ("nll","ppl","accuracy","logit_rmse","route_change","word_accuracy","wire_kib_target")},
                encoded_bytes=int(tot[9]),value_bytes=int(tot[10]),param_bytes=int(tot[11]),header_bytes=int(tot[12]),
                dispatch_extra_bytes=0,sends=int(tot[13]),persistent_peak_bytes=mem,
                state_bytes_per_padded_token=max(x["persistent_state_bytes"]/x["padded_positions"] for x in forarm),
                logical_state_read_write_bytes=int(tot[14]),encoder_seconds=tot[15],decoder_seconds=tot[16],
                store_seconds=sum(x["store_update_seconds"] for x in forarm),forward_seconds=sum(x["seconds"] for x in forarm),
                revisit_fraction=tot[17]/max(tot[13],1),mean_revisit_delay=tot[18]/max(tot[17],1)))
            for k,v in m.items():
                lo,hi=np.quantile(d[k],[.025,.975]);intervals.append(dict(split=split,arm=a.key,metric=k,value=v,lo95=lo,hi95=hi))
        pairs=[]
        for b in ("2","3"):
            x=b+"_proposed"
            pairs.extend((x,y) for y in ("native","grouped","v1_cr",b+"_strongest",b+"_matched",b+"_rotation",b+"_compact_echo"))
            pairs.append((b+"_cr",b+"_cr_matched"))
        pairs.extend([("2_proposed","2_full_echo"),("2_full_echo","2_compact_echo"),("v1_cr","v1_plain")])
        for lhs,rhs in dict.fromkeys(pairs):
            a,b=roles[lhs],roles[rhs]
            for k,val in observed[a].items():
                if k not in observed[b]:continue
                diff=boot[a][k]-boot[b][k];q=np.quantile(diff,[.05/6,.025,.95,.975,1-.05/6])
                primary=(split=="lambada" and lhs=="2_proposed" and rhs in ("2_strongest","v1_cr","2_compact_echo") and k=="nll")
                paired.append(dict(split=split,lhs=lhs,rhs=rhs,metric=k,
                    delta=val-observed[b][k],lo95=q[1],hi95=q[3],one_sided_upper95=q[2],
                    primary=int(primary),family_lo=q[0] if primary else "",family_hi=q[4] if primary else ""))
    write(OUT/"summary.csv",sorted(summary,key=lambda x:(x["split"],x["arm"])))
    write(OUT/"paired.csv",paired);write(OUT/"intervals.csv",intervals)
if __name__=="__main__":summarize()
