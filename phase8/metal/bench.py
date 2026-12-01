"""Paired native M4 two-leg timings. Each result is atomically written and tied to source hashes."""
import argparse
import json
import os
import platform
import random
import tempfile
from audit import *
from timer import library

SEED=81721
def read(p):return json.loads(Path(p).read_bytes())

def write(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w",dir=p.parent,delete=False) as f:
        json.dump(x,f,indent=2,allow_nan=False);f.write("\n")
    Path(f.name).replace(p)

def source_lock():
    sources=[*SOURCES,HERE/"runtime.py",HERE/"audit.py",HERE/"bench.py",HERE/"PROTOCOL.md",
             ROOT/"phase6/resident/timer.py",ROOT/"phase6/resident/timer.mm",ROOT/"phase8/codec/packets.py",
             ROOT/"phase8/codec/live.py",ROOT/"phase4/wire4.py",ROOT/"phase3/codec.py",ROOT/"phase3/offset.py",
             ROOT/"phase4/prediction.py",ROOT/"phase7/integer/fixtures.py"]
    return {str(p.relative_to(ROOT)):sha(p) for p in sources}

def run_one(a,model,n,layer,configs,reps,folder):
    distinct={};alias={}
    for name,spec in configs.items():
        key=json.dumps(spec,sort_keys=True);alias[name]=distinct.setdefault(key,name)
    identity=dict(model=model,n=n,layer=layer,specs=configs,aliases=alias,source=source_lock(),reps=reps,
                  registered=sha(ROOT/"phase8/design/PROTOCOL.md"),final_lock=sha(a.selection) if a.selection else None)
    path=folder/model/f"layer{layer:02d}-n{n}.json"
    if path.exists():
        record=read(path);assert record["identity"]==identity
        return record
    c=Capture(model,layer,n)
    programs={name:Program(c,configs[name],a.lib) for name in distinct.values()}
    parity={k:audit(p) for k,p in programs.items()}
    order=[];seed=SEED+layer*29+n+(model=="granite")
    rng=random.Random(seed);samples={k:[] for k in programs}
    for i in range(reps+3):
        arms=list(programs);rng.shuffle(arms)
        for k in arms:
            prog=programs[k]
            if prog.spec["feedback"]:
                prog.clear() # reset to the same private input history in every independent trial
            v=timed(prog.run)
            if i>=3:samples[k].append(list(v))
        if i>=3:order.append(arms)
    rec=dict(identity=identity,device=platform.platform(),torch=str(torch.__version__),hardware="Apple M4",
             load=os.getloadavg(),seed=seed,order=order,bindings=c.bindings,warmups=3,archived_source=str(c.source.name),
             parity=parity,bytes={k:[v.dispatch.nbytes,v.ret.nbytes] for k,v in programs.items()},
             columns=["device_command_buffer_microseconds","synchronized_wall_microseconds"],
             samples=samples,p50={k:np.median(v,0).tolist() for k,v in samples.items()})
    write(path,rec)
    print(model,layer,n,{k:round(v[0],1) for k,v in rec["p50"].items()},flush=True)
    del programs
    return rec

def traffic(model):
    d=ROOT/"phase8/codec/results/baselines"/model
    cases=[]
    for p in sorted(d.glob("batch*.json")):
        for r in read(p)["arms"]["bf16_grouped"]:cases.append(r["layers"]["messages"])
    assert len(cases)==12, (d,len(cases))
    return np.asarray(cases,dtype=np.int64).sum(0)

def aggregate(rows,model,path):
    weights=traffic(model);weights=weights/weights.sum()
    roles=["primary","finalist","ordinary"];stats={}
    allq={k:all(all(q["qualified"] for q in r["parity"][r["identity"]["aliases"][k]]) for r in rows) for k in roles}
    scores=np.asarray([[r["samples"][r["identity"]["aliases"][k]] for k in roles] for r in rows])
    assert len(rows)==len(weights)
    weighted=np.einsum("l,lkrm->krm",weights,scores)
    raw=weighted[:,:,0];draw=np.random.default_rng(SEED).integers(raw.shape[1],size=(20000,raw.shape[1]))
    for i in (0,2):
        d=raw[1]-raw[i];bt=np.median(d[draw],axis=1)
        stats["finalist_minus_"+roles[i]]=dict(median_us=float(np.median(d)),upper95_us=float(np.quantile(bt,.95)),
                                                two_sided95_us=np.quantile(bt,[.025,.975]).tolist())
    upper=stats["finalist_minus_primary"]["upper95_us"]
    res=dict(model=model,roles=roles,dispatch_and_return=True,weights=weights.tolist(),counts=traffic(model).tolist(),
             rows=[r["identity"]["layer"] for r in rows],weighted_p50_us=np.median(weighted,1).tolist(),
             equal_layer_p50_us=np.median(scores.mean(0),1).tolist(),weighted_paired_us=weighted.tolist(),differences=stats,
             timing_screen=upper<=0,qualified=allq,passed=bool(upper<=0 and allq["finalist"] and allq["primary"]))
    write(path,res)

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["baseline","final"])
    p.add_argument("--selection",type=Path,help="Frozen JSON object: model -> primary/finalist/ordinary -> layer specs")
    p.add_argument("--output",type=Path,default=HERE/"results")
    p.add_argument("--models",nargs="+",choices=["granite","olmoe"],default=["granite","olmoe"]);a=p.parse_args()
    torch.set_num_threads(1);a.lib=shader();library();folder=a.output/a.stage
    if a.stage=="final" and not a.selection:p.error("Finalist measurements require a frozen schedule file.")
    for model in a.models:
        depth=16 if model=="olmoe" else 24
        if a.stage=="baseline":
            cfg=baselines(model)
            for n in (8,96,1024):run_one(a,model,n,5,{k:v[5] for k,v in cfg.items()},11,folder)
        else:
            cfg=read(a.selection)[model];assert set(cfg)=={"primary","finalist","ordinary"}
            for n in (8,96,1024):
                rows=[run_one(a,model,n,l,{k:v[l] for k,v in cfg.items()},31 if n==1024 else 11,folder) for l in range(depth)]
                aggregate(rows,model,folder/model/f"aggregate-n{n}.json")

if __name__=="__main__":main()
