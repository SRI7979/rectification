"""Development, independent selection and configuration roles. No confirmation outcomes are read."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import math
import numpy as np
from environment4 import HERE4,RESULT,CACHE4,read,locked,seed_model
from wire4 import Arm4,parts4
from live4 import run

native=Arm4("native",bits=0,codec="bf16")
grouped=replace(native,method="grouped")
fitted=Arm4(codec="offset")
rotated=Arm4(codec="lloyd",group=16,rot=-32,fit="ls")
def cr(a,g=.75,storage="q8"):return replace(a,method="rect",gain=g,storage=storage)
def single(a,beta):
    return cr(a) if beta==0 else replace(cr(a),method="single",beta=beta)
def dual(a):return replace(cr(a),method="echo")
core=(fitted,rotated)
cheap=[replace(fitted,codec="minmax"),replace(rotated,fit="rms"),replace(rotated,fit="rms",param="e5m2")]
wide=Arm4(bits=3,group=256,rot=128,codec="sym")
def uniq(x):return list(dict.fromkeys(x))
def size(a):return sum(parts4(a,2048))
def spec(arms):return [asdict(a) for a in uniq(arms)]
def first():
    arms=[native,grouped]
    for a in core:
        arms.extend([a,cr(a,.5),cr(a),cr(a,1.),single(a,.3),single(a,.7),dual(a)])
    arms.extend(replace(cr(fitted),cap=k) for k in (1,2,4))
    for a in cheap+[wide]:arms.extend([a,cr(a)])
    return uniq(arms)
def additional():
    arms=[native,replace(fitted,mean=True),replace(cr(fitted),mean=True),replace(fitted,mean=2),replace(cr(fitted),mean=2)]
    gate=read(RESULT/"predict_gate.json")
    for name in gate["promoted"]:
        arms.extend(replace(a,prediction=name) for a in (fitted,cr(fitted),dual(fitted),single(fitted,.3),single(fitted,.7)))
    return uniq(arms)
def path(stage,a):
    p=RESULT/stage/(a.key+".json")
    if stage=="dev" and not p.exists():
        p=RESULT/"dev_extra"/(a.key+".json")
    return p
def result(stage,a):return read(path(stage,a))
def item_nll(stage,a):
    return np.array([i["nll_sum"]/i["tokens"] for i in result(stage,a)["items"]])
def nll(stage,a):return float(item_nll(stage,a).mean())
def mem(stage,a):
    d=result(stage,a);return d["persistent_state_bytes"]/d["padded_positions"]
def best(arms,stage,tie=.005):
    arms=uniq(arms);scores={a:nll(stage,a) for a in arms};best_loss=min(scores.values())
    # Tie order is scientific: retained state per position, byte cap, static footprint, quality.
    def static(a):
        pred=read(RESULT/"predict_gate.json").get("static_bytes",{}).get(a.prediction,0) if a.prediction else 0
        return pred+({0:0,1:128,2:512}[int(a.mean)])+(abs(a.rot)**2*4 if a.rot else 0)+(4*2**a.bits if a.codec=="lloyd" else 0)
    return min((a for a in arms if scores[a]<=best_loss+tie),
               key=lambda a:(mem(stage,a),size(a),static(a),scores[a],a.key))
def selection():
    arms=[native,grouped,fitted,rotated,cr(fitted)]
    for a in core:
        k=best([cr(a,g) for g in (.5,.75,1.)],"dev")
        s=best([single(a,b) for b in (0.,.3,.7)],"dev")
        arms.extend([k,s,replace(k,storage="bf16"),replace(s,storage="bf16"),dual(a),cr(a)])
    fixed_gain=nll("dev",fitted)-nll("dev",cr(fitted))
    for a in [replace(cr(fitted),cap=k) for k in (1,2,4)]+[replace(fitted,mean=True),replace(cr(fitted),mean=True),replace(fitted,mean=2),replace(cr(fitted),mean=2)]:
        if nll("dev",a)<=nll("dev",fitted)-.5*max(fixed_gain,0) or (a.method=="plain" and nll("dev",a)<=nll("dev",fitted)+.005):
            arms.append(a)
    for a in cheap:
        if nll("dev",a)<=min(nll("dev",fitted),nll("dev",rotated))+.01 or size(a)<min(size(fitted),size(rotated)):
            arms.extend([a,cr(a)])
    proposed=additional()
    for a in proposed:
        if a.prediction and nll("dev",a)<=nll("dev",replace(a,prediction=""))-.005:
            arms.append(a)
    # A single higher-rate exploratory choice, outside the primary budget.
    arms.extend([wide,cr(wide)])
    return uniq(arms)
def roles():
    pool=[a for a in selection() if a.bits and size(a)<=784]
    primary=best(pool,"select")
    plain=best([a for a in pool if a.method=="plain" and not a.mean and not a.prediction],"select")
    single_candidates=[]
    for c in core:
        a=best([single(c,b) for b in (0.,.3,.7)],"dev")
        single_candidates.extend([a,replace(a,storage="bf16")])
    single_candidates.extend(a for a in pool if a.prediction and (a.method=="single" or (a.method=="rect" and a.gain==.75)))
    dual_candidates=[a for a in pool if a.method=="echo"]
    result_roles=dict(native=native,grouped=grouped,primary=primary,ordinary=plain,
                matched=primary.ordinary(),single=best(single_candidates,"select"),
                dual=best(dual_candidates,"select"),
                frozen_cr=cr(fitted),stateless_rotation=rotated)
    result_roles["dual_unpredicted"]=best([dual(a) for a in core],"select")
    result_roles["wide_three_bit"]=best([wide,cr(wide)],"select")
    eligible=[a for a in pool if a.prediction]
    predictive=best(eligible,"select") if eligible else None
    if predictive:
        result_roles["predict_finalist"]=predictive
        result_roles["fitted_ordinary"]=fitted
        result_roles["predict_stateless"]=replace(fitted,prediction=predictive.prediction)
        result_roles["predict_cr"]=replace(cr(fitted),prediction=predictive.prediction)
        result_roles["predict_dual"]=replace(dual(fitted),prediction=predictive.prediction)
    return result_roles
def main(stage):
    if (RESULT/"freeze.json").exists():raise ValueError("Sealed study; use a fresh output directory")
    arms=first() if stage=="dev" else additional() if stage=="dev_extra" else selection()
    docs=read(RESULT/("select.json" if stage=="select" else "dev.json"))["items"]
    locked(RESULT/(stage+"_plan.json"),dict(arms=spec(arms),item_ids=[x["id"] for x in docs]))
    run(seed_model(CACHE4),docs,arms,RESULT/stage)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("dev","dev_extra","select"))
    main(p.parse_args().stage)
