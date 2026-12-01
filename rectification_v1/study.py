"""Stages are development, freeze and blinded evaluation. Files are resumable by batch."""
import argparse
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
from pathlib import Path

import numpy as np
from audit import verify_files,ROOT,HERE
from data import sample,filehash
from method import Arm,width_bytes
from runner import Batch,save,seed_model,source_hash

PILOT=ROOT/"olmoe/results"


def load(p):
    return json.loads(p.read_text())


def locked_object(path,obj):
    if path.exists():
        if load(path)!=obj:raise ValueError(f"Existing inputs or protocol differ at {path}")
    else:save(path,obj)


def loss(result):
    return sum(x["nll_sum"] for x in result["items"])/sum(x["tokens"] for x in result["items"])


def dev(cache,out):
    if (out/"freeze.json").exists():raise ValueError("Frozen study: use a new directory for new development")
    locked_object(out/"development_sources.json",source_hash())
    data=sample(cache,"dev",PILOT)
    locked_object(out/"dev_inputs.json",data)
    batch=Batch(seed_model(cache),data["items"],out/"dev")
    arms={}
    def run(a):
        if a.key not in arms:arms[a.key]=batch.run(a)
        return arms[a.key]
    def pick(candidates,tol=.005):
        vals={a:loss(run(a)) for a in candidates}
        best=min(vals.values())
        return min((a for a in vals if vals[a]<=best+tol),
                   key=lambda a:(sum(width_bytes(a.bits,a.group,a.codec,a.scale_bytes)),vals[a],a.key))
    run(Arm("native"));run(Arm("grouped"))
    selection={}
    for bits in (4,2):
        start=Arm("rect",bits,gain=1,storage="fp32")
        run(start.plain())
        active=[replace(start,gain=g) for g in (.25,.5,.75,1)]
        gain=pick(active,0)
        syms=[replace(gain,group=g) for g in (16,32,64,128)]
        sym=pick(syms)
        affine=replace(sym,group=sym.group*2,codec="affine")
        capacity=pick([sym,affine])
        base=run(capacity)
        storage_candidates=[(capacity,0.)]
        for kind in ("bf16","q8"):
            a=replace(capacity,storage=kind);r=run(a)
            d=np.array([(v["nll_sum"]-z["nll_sum"])/v["tokens"] for v,z in zip(r["items"],base["items"])])
            draws=np.random.default_rng(1604).integers(len(d),size=(10000,len(d)))
            storage_candidates.append((a,float(np.quantile(d[draws].mean(1),.975))))
        chosen=min((a for a,hi in storage_candidates if hi<=.02),key=lambda a:run(a)["persistent_state_bytes"])
        plains=[a.plain() for a in syms]+[affine.plain()]
        ordinary=pick(plains)
        echoes=[replace(a,method="echo",storage="fp32",gain=g) for a in [sym,affine] for g in (.75,1)]
        echo=pick(echoes,0)
        if bits==4:
            sparse=run(replace(capacity,storage="sparse"))
            dense=run(replace(capacity,storage="bf16"))
            assert [i["nll_sum"] for i in sparse["items"]]==[i["nll_sum"] for i in dense["items"]]
            for d in (4,8):
                for a in (chosen,chosen.plain()):run(replace(a,depth=d))
            for a in (chosen,chosen.plain()):run(replace(a,ranks=32))
        pilot=Arm("rect",bits,gain=1,storage="fp32",scale_bytes=4)
        roles={"rect":chosen,"matched_plain":chosen.plain(),"best_plain":ordinary,"echo":echo,
               "echo_plain":echo.plain(),"pilot":pilot,"pilot_plain":pilot.plain(),"same_fp32":capacity}
        selection[str(bits)]={"roles":{k:asdict(v) for k,v in roles.items()},
             "storage_upper_95":{a.storage:v for a,v in storage_candidates},"best_symmetric_group":sym.group}
    for a in (Arm("plain",1,codec="sign"),Arm("rect",1,gain=1,storage="bf16",codec="sign")):run(a)
    save(out/"selection.json",selection)


def freeze(out):
    files=[out/"selection.json",out/"dev_inputs.json",out/"development_sources.json",*sorted((out/"dev").glob("*.json"))]
    assert load(out/"development_sources.json")==source_hash()
    lock=dict(protocol_sources=source_hash(),pilot_manifest=filehash(HERE/"pilot.sha256.json"),
              files={str(p.relative_to(out)):filehash(p) for p in files},selection=load(out/"selection.json"))
    dest=out/"freeze.json"
    if dest.exists():
        record=load(dest);assert {k:record[k] for k in lock}==lock
    else:
        lock["utc"]=datetime.now(timezone.utc).isoformat();save(dest,lock)
    return load(dest)


def test(cache,out):
    if not (out/"freeze.json").exists():raise ValueError("Evaluation requires a pre-existing freeze")
    lock=freeze(out)
    model=seed_model(cache)
    for name in ("wiki","lambada","arc"):
        path=out/(name+"_inputs.json")
        data=sample(cache,name,PILOT)
        locked_object(path,data)
        configs=[Arm("native"),Arm("grouped")]
        for b in (("4","2") if name=="wiki" else ("4",)):
            roles=lock["selection"][b]["roles"]
            names=roles if name=="wiki" else ["rect","matched_plain","best_plain","echo","echo_plain"]
            configs.extend(Arm(**roles[n]) for n in names)
        configs=list(dict.fromkeys(configs))
        for i in range(0,len(data["items"]),16):
            items=data["items"][i:i+16];dest=out/name/f"batch{i//16:02d}"
            if all((dest/(a.key+".json")).exists() for a in configs):continue
            batch=Batch(model,items,dest)
            for arm in configs:batch.run(arm)
    save(out/"completed.json",dict(freeze_sha256=filehash(out/"freeze.json"),pilot_files_verified=verify_files()))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["dev","freeze","test"])
    p.add_argument("--cache",required=True,type=Path);p.add_argument("--out",required=True,type=Path)
    a=p.parse_args();verify_files()
    if a.stage=="dev":dev(a.cache,a.out)
    elif a.stage=="freeze":freeze(a.out)
    else:test(a.cache,a.out)
