"""Successive promotion using only WikiText validation scores."""
import argparse
from dataclasses import asdict,replace
from functools import partial
from common import HERE,OUT,V1,CACHE,read,locked,seed_model,dev_items
from codec import Arm,parts
from live import run_batch

native=Arm("native",0,codec="bf16")
grouped=replace(native,method="grouped")
v1plain=Arm(codec="affine")
def cr(a,storage="q8"):
    return replace(a,method="rect",gain=.75,storage=storage)
def echo(a,storage):
    return replace(a,method="echo",gain=.75,storage=storage)
v1cr=cr(v1plain,"bf16")
v1echo=echo(v1plain,"fp32")
def size(a):return sum(parts(a))
def dedup(arms):return list(dict.fromkeys(arms))
def score(stage,a):
    path=OUT/stage/(a.key+".json")
    if stage=="screen" and not path.exists():path=OUT/"challenge"/(a.key+".json")
    data=read(path)
    return sum(i["nll_sum"] for i in data["items"])/sum(i["tokens"] for i in data["items"])
def pick(arms,stage):
    arms=dedup(arms);vals={a:score(stage,a) for a in arms}
    best=min(vals.values())
    mem={"none":0,"q8":1,"bf16":2,"fp32":4}
    return min((a for a in arms if vals[a]<=best+.005),
               key=lambda a:(size(a),mem[a.storage]*(2 if a.method=="echo" else 1),vals[a],a.key))
def trace_finalists(bits):
    grid=read(OUT/"trace_screen.json")["trials"]
    rows=[(Arm(**x["arm"]),x["relative_sse"]) for x in grid
          if x["arm"]["codec"] in ("lloyd","asym") and x["arm"]["rot"] and x["arm"]["bits"]==bits]
    def lowest(records):
        best=min(v for _,v in records)
        return min((a for a,v in records if v<=best*1.02),key=lambda a:(size(a),dict(records)[a],a.key))
    large=lowest(rows)
    smaller=lowest([(a,v) for a,v in rows if size(a)<size(large)])
    same_no_rot=replace(large,rot=0)
    return large,smaller,same_no_rot
def screen():
    arms=[native,grouped,v1plain,v1cr,v1echo,replace(v1plain,rot=32),replace(v1cr,rot=32),
          replace(v1echo,rot=32),Arm(bits=4,codec="sym"),
          replace(cr(Arm(bits=4,codec="sym")),gain=1.)]
    for b in (2,3,4):
        large,small,no=trace_finalists(b)
        arms.extend([large,cr(large),no])
        if b!=4:arms.extend([small,cr(small),cr(no),echo(large,"q8")])
    # Development-only factorial for a static next-router projection.
    two,_,no=trace_finalists(2)
    arms.extend(replace(a,spatial=True) for a in (no,two,cr(no),cr(two)))
    return dedup(arms)
def expand():
    arms=[native,grouped,v1plain,v1cr,v1echo]
    for bits in (2,3):
        large,small,no=trace_finalists(bits)
        from challenge import selected
        challengers=[a for a in selected() if a.bits==bits]
        candidates=[large,small,no,*challengers]
        if bits==2:candidates.extend([v1plain,replace(v1plain,rot=32)])
        best_plain=pick(candidates,"screen")
        best_rot=pick([a for a in candidates if a.rot],"screen")
        temporal=[cr(a) for a in (large,small,no,*challengers)]
        if bits==2:temporal.extend([v1cr,replace(v1cr,rot=32)])
        best_cr=pick(temporal,"screen")
        arms.extend([best_plain,best_rot,best_cr,best_cr.plain(),echo(best_cr.plain(),"q8"),
                     echo(best_cr.plain(),"fp32"),cr(best_cr.plain(),"bf16")])
        if bits==2:
            # Keep strong ordinary and smaller candidate under the same cap.
            arms.extend([large,small])
            for base in (large,no,cr(large),cr(no)):
                shaped=replace(base,spatial=True)
                if score("screen",shaped) < score("screen",base)-.005:
                    arms.extend([shaped,base])
    return dedup(arms)
def choose_roles():
    roles={"native":native,"grouped":grouped,"v1_cr":v1cr,"v1_plain":v1plain,"v1_echo":v1echo}
    arms=expand()
    for bits in (2,3):
        subset=[a for a in arms if a.bits==bits]
        temporal=pick([a for a in subset if a.method=="rect"],"expanded")
        strongest=pick([a for a in subset if a.method=="plain" and not a.spatial],"expanded")
        rotation=pick([a for a in subset if a.method=="plain" and a.rot and not a.spatial],"expanded")
        # The selected proposal may have no ledger if that is the development optimum.
        proposed=pick([temporal,strongest]+[a for a in subset if a.spatial],"expanded")
        roles.update({f"{bits}_{k}":v for k,v in dict(proposed=proposed,cr=temporal,cr_matched=temporal.plain(),matched=proposed.plain(),
                    strongest=strongest,rotation=rotation,compact_echo=echo(proposed.plain(),"q8")).items()})
        if bits==2:roles["2_full_echo"]=echo(proposed.plain(),"fp32")
    return roles
def execute(stage):
    if (OUT/"freeze.json").exists():raise RuntimeError("Development sealed; use a new result directory")
    model=seed_model(CACHE)
    if stage=="expanded":
        from challenge import execute as challenge
        challenge(model)
    if stage=="screen":arms=screen();items=dev_items(2,6,64)
    elif stage=="expanded":arms=expand();items=dev_items(6,12,96)
    else:
        roles=choose_roles()
        arms=[native]
        for g,p in [(16,"block"),(16,"interleave"),(32,"block"),(64,"block")]:
            for a in [roles["2_proposed"],roles["2_matched"],roles["2_cr"],grouped]:
                arms.append(replace(a,ranks=g,placement=p))
        items=dev_items(2,6,64)
    locked(OUT/(stage+"_plan.json"),dict(arms=[asdict(a) for a in dedup(arms)],items=items))
    run_batch(model,items,dedup(arms),OUT/stage)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("stage",choices=["screen","expanded","ranks"])
    execute(parser.parse_args().stage)
