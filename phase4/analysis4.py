"""Locked estimands for article/item-paired uncertainty, rates and resource measurements."""
import argparse
import csv
from dataclasses import asdict
import math
import numpy as np
from environment4 import HERE4,RESULT,read,filehash
from confirm4 import verify_lock,check_run,batches,FAMILY
from study4 import Arm4,size
from wire4 import parts4

def write_csv(path,data):
    assert data
    fields=list(dict.fromkeys(k for row in data for k in row))
    with path.open("w",newline="") as f:
        out=csv.DictWriter(f,fields);out.writeheader();out.writerows(data)
def sum_layers(row,k):return sum(row.get("layers",{}).get(k,[]))
def vec(r):
    return [r["tokens"],r["nll_sum"],r["correct"],r["n_logits"],r["logit_sse"],r["route_total"],r["route_changed"],
            r["missing_experts"],r.get("task_correct",0),r.get("task_nll",0),int("choices" in r or "task_correct" in r),
            sum_layers(r,"encoded_bytes"),sum_layers(r,"remote"),sum_layers(r,"base_dispatch")]
def metrics(v,a,task):
    n,loss,ok,nlog,sse,nr,changed,missing,choice,closs,questions,wire,groups,dispatch=np.asarray(v).T
    d=dict(nll=loss/n,ppl=np.exp(loss/n),accuracy=ok/n,logit_rmse=np.sqrt(sse/nlog),
           routing_change=changed/nr,missing_expert_fraction=missing/(8*nr))
    if a.method!="native":
        d.update(return_bytes_per_target=wire/n,dispatch_bytes_per_target=dispatch/n,total_bytes_per_target=(wire+dispatch)/n)
    if task:d.update(choice_accuracy=choice/questions,choice_nll=closs/questions)
    return d
def recheck(r,a):
    assert r["tokens"]>0 and r["layer_changed"][0]==0 and len(r["layer_changed"])==16
    if a.method=="native":return
    l=r["layers"];p=parts4(a,2048)
    for j,count in enumerate(l["remote"]):
        assert [l[k][j] for k in ("payload","scales","header")]==[count*n for n in p]
        assert l["encoded_bytes"][j]==count*sum(p)
    if a.prediction:assert sum(l["endpoint_disagreement_sse"])==0.
def cost_row(a,runs):
    items=[r for rec in runs for r in rec["items"]]
    def tot(k):return sum(sum_layers(r,k) for r in items)
    def peak(k):return max((max(r.get("layers",{}).get(k,[0.])) for r in items),default=0.)
    pred=read(RESULT/"predict_gate.json")["static_bytes"].get(a.prediction,0)
    temp={x["key"]:x["measured"] for x in read(RESULT/"cost.json")["rows"] if x["messages"]==96}
    probe=temp.get(a.ordinary().key)
    decoder_peak=probe["decode"]["torch_incremental_peak"] if probe else ""
    if a.mean:
        samples=read(HERE4/"attribution_results/decoder_bench.json")["rows"]
        m=next(r["measurements"] for r in samples if r["messages"]==96)
        key=next(k for k in m if k.startswith("layer_code_")) if a.mean==2 else "layer_code"
        decoder_peak=m[key]["torch_incremental_peak"]
    sends=int(tot("remote"));wire=float(tot("encoded_bytes"));dispatch=float(tot("base_dispatch"))
    slots=(int(dispatch)-sends*4112)//3
    assert int(dispatch)==sends*4112+slots*3
    rank=32 if a.prediction=="shared32" else 0
    macs=(slots*(2048+rank*rank+rank)+sends*2*2048*rank) if a.prediction else 0
    nonreused=(slots*(2048+rank*rank)+sends*2*2048*rank)*2 if a.prediction else 0
    return dict(key=a.key,method=a.method,bits=a.bits,codec=a.codec,group=a.group,prediction=a.prediction,
        parameter_format=a.param,rotate=a.rot,feedback_gain=a.gain,ema_beta=a.beta,state_format=a.storage,cap=a.cap,decoder_table=int(a.mean),
        packet_bytes=size(a) if a.method!="native" else "",return_bytes=int(tot("encoded_bytes")),value_bytes=int(tot("payload")),
        scale_offset_bytes=int(tot("scales")),header_bytes=int(tot("header")),dispatch_bytes=int(tot("base_dispatch")),
        dispatch_extra_bytes=int(tot("extra_dispatch")),remote_sends=sends,
        same_fanout_return_saving=1-wire/(4112*sends) if sends else "",
        same_fanout_total_saving=1-(wire+dispatch)/(4112*sends+dispatch) if sends else "",local_groups=int(tot("local")),
        state_peak_bytes=max(x["persistent_state_bytes"] for x in runs),
        state_bytes_per_padded_position=max(x["persistent_state_bytes"]/x["padded_positions"] for x in runs),
        remote_expert_slots=slots,predictor_macs_each_endpoint=macs,predictor_parameter_bytes_each_endpoint_no_reuse=nonreused,
        predictor_bytes_per_rank=pred,conditional_table_bytes={0:0,1:128,2:512}[int(a.mean)],
        codec_static_bytes=4*abs(a.rot)**2+(2048*4 if a.rot>0 else 0)+(4*2**a.bits if a.codec=="lloyd" else 0),
        cap_table_overlap_peak_bytes=int(peak("packing_scratch_peak_bytes")),state_read_write_bytes=int(tot("state_traffic")),
        cap_payload_repacking_floor_bytes=int(tot("repack_lower_bytes")),encode_seconds=tot("encoder_s"),decode_seconds=tot("decoder_s"),
        prediction_seconds=tot("prediction_s"),state_update_seconds=sum(x["store_update_seconds"] for x in runs),
        active_forward_seconds=sum(x["seconds"] for x in runs),
        isolated_96_encode_torch_temp_bytes=probe["encode"]["torch_incremental_peak"] if probe else "",
        isolated_96_decode_torch_temp_bytes=decoder_peak,
        corrected_sends=int(tot("corrected_sends")),correction_sse=tot("correction_sse"),expired_sse=tot("expired_sse"),
        expired_rows=int(tot("expired_rows")),source_sse=tot("source_sse"),direct_sse=tot("direct_sse"),
        endpoint_disagreement_sse=tot("endpoint_disagreement_sse"))
def row_metrics(a,runs,task):
    items=[r for rec in runs for r in rec["items"]]
    for r in items:recheck(r,a)
    items.sort(key=lambda x:x["cluster"])
    assert len({r["cluster"] for r in items})==len(items)
    matrix=np.array([vec(i) for i in items],dtype=np.float64)
    total=matrix.sum(0)
    stats=dict(clusters=len(items),targets=int(total[0]),**metrics(total,a,task),**cost_row(a,runs))
    return [r["cluster"] for r in items],matrix,stats
def development():
    rows=[]
    for stage in ("dev","dev_extra","select"):
        plan=read(RESULT/(stage+"_plan.json"));inputs=read(RESULT/("select.json" if stage=="select" else "dev.json"))["items"]
        for spec in plan["arms"]:
            a=Arm4(**spec);records=[check_run(RESULT/stage/(a.key+".json"),a,inputs)]
            _,_,stats=row_metrics(a,records,False)
            rows.append(dict(stage=stage,**stats))
    write_csv(RESULT/"development.csv",rows)
def analysis():
    lock=verify_lock()
    summary=[];paired=[];intervals=[]
    for split in ("confirm","arc"):
        done=read(RESULT/(split+"_complete.json"));assert done["freeze_sha256"]==filehash(RESULT/"freeze.json")
        roles={k:Arm4(**lock["roles"][k]) for k in done["roles"]}
        diffs={};absolute={};dstat={}
        chunks=batches(split);gold=sorted(r["cluster"] for batch in chunks for r in batch);n=len(gold)
        draws=np.random.default_rng(lock["bootstrap_seed"]).integers(n,size=(lock["resamples"],n))
        counts=np.array([np.bincount(i,minlength=n) for i in draws],dtype=float)
        for a in dict.fromkeys(roles.values()):
            recs=[check_run(RESULT/split/f"batch{j:02d}"/(a.key+".json"),a,docs) for j,docs in enumerate(chunks)]
            clusters,x,stats=row_metrics(a,recs,split=="arc");assert clusters==gold
            bootstrap=metrics(counts@x,a,split=="arc")
            tag="|".join(k for k,v in roles.items() if v==a)
            summary.append(dict(split=split,roles=tag,**stats))
            absolute[a]=stats;dstat[a]=bootstrap
            for k,samples in bootstrap.items():
                lo,hi=np.quantile(samples,[.025,.975])
                intervals.append(dict(split=split,key=a.key,roles=tag,metric=k,value=stats[k],lo95=lo,hi95=hi))
        if "grouped" in roles:
            g=absolute[roles["grouped"]]
            for r in summary:
                if r["split"]==split and r["remote_sends"]:
                    r["return_saving_vs_grouped"]=1-r["return_bytes"]/g["return_bytes"]
                    r["dispatch_plus_return_saving_vs_grouped"]=1-(r["return_bytes"]+r["dispatch_bytes"])/(g["return_bytes"]+g["dispatch_bytes"])
        pairs=[("primary",k) for k in roles if k!="primary"]
        if "wide_three_bit" in roles:pairs.append(("wide_three_bit","native"))
        if "fitted_ordinary" in roles:pairs.append(("frozen_cr","fitted_ordinary"))
        if "dual_unpredicted" in roles:
            same=next((role for role,a in roles.items() if a==roles["dual_unpredicted"].ordinary()),None)
            if same:pairs.append(("dual_unpredicted",same))
        if "predict_finalist" in roles:
            pairs.extend(("predict_finalist",k) for k in ("ordinary","fitted_ordinary","frozen_cr","dual_unpredicted",
                         "predict_stateless","predict_cr","predict_dual","single","dual") if k in roles)
        if "predict_stateless" in roles:
            pairs += [("predict_stateless",k) for k in ("predict_cr","predict_dual","matched","frozen_cr","stateless_rotation")]
            # If the overall winner uses another codec, use the always-fitted comparison where available.
            from study4 import fitted
            exact=next((k for k,v in roles.items() if v==fitted),None)
            if exact:pairs.append(("predict_stateless",exact))
        for lhs,rhs in dict.fromkeys(pairs):
            a,b=roles[lhs],roles[rhs]
            for k in dstat[a].keys()&dstat[b].keys():
                diff=dstat[a][k]-dstat[b][k]
                l,lo,up,hi,h=np.quantile(diff,[.05/6,.025,.95,.975,1-.05/6])
                prim=(split=="confirm" and lhs=="primary" and rhs in FAMILY and k=="nll")
                paired.append(dict(split=split,lhs=lhs,rhs=rhs,identical_configuration=int(a==b),metric=k,
                    delta=absolute[a][k]-absolute[b][k],lo95=lo,hi95=hi,upper95=up,primary=int(prim),
                    family_lo=l if prim else "",family_hi=h if prim else ""))
    write_csv(RESULT/"summary.csv",summary);write_csv(RESULT/"intervals.csv",intervals)
    write_csv(RESULT/"paired.csv",sorted(paired,key=lambda x:(x["split"],x["lhs"],x["rhs"],x["metric"])))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("development","final"))
    if p.parse_args().stage=="development":development()
    else:analysis()
