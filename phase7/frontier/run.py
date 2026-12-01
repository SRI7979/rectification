"""Run one authorized, predeclared cohort on the frozen article panel, resumable by batch."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import tempfile
from time import perf_counter

from model import GROUPED,HERE,JOINT,METHODS,ROOT,load,score,shared

DESIGN = HERE.parent/"design"
BATCH = 8
SCORERS = (HERE/"model.py",Path(__file__).resolve())

def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def authorize(model,look):
    p=DESIGN/"freeze.json"
    freeze=shared.read(p)
    sources={str(i.relative_to(ROOT)):shared.filehash(i) for i in SCORERS}
    assert sources==freeze["wp1_scorer"]
    assert shared.filehash(DESIGN/"panel.json")==freeze["panel_sha256"]
    looks=freeze["looks"]
    assert looks==sorted(set(looks)) and look in looks
    ix=looks.index(look)
    if ix:
        prior=shared.read(DESIGN/"looks"/f"look{looks[ix-1]:05}.json")
        assert not prior["stop"] and prior["next_look"]==look
        assert prior["freeze_sha256"]==shared.filehash(p)
        names=prior["required_arms"]
        if isinstance(names,dict):names=names[model]
    else:
        names=list(METHODS)
    if not names:raise ValueError("No remaining model work at this look")
    if not set(names)<=set(METHODS):raise ValueError("Unregistered method")
    methods=[m for m in METHODS.values() if m.name in names or m in (GROUPED,JOINT)]
    first=looks[ix-1] if ix else 0
    assert first%BATCH==0 and look%BATCH==0
    f=shared.read(DESIGN/"panel.json")["items"]
    assert look<=len(f)
    rows=[dict(id=d["id"],cluster=d["cluster"],ids=d["ids"] if model=="olmoe" else d["granite_ids"]) for d in f[:look]]
    for d in rows:assert len(d["ids"])>=2
    assert len({d["cluster"] for d in rows})==len(rows)
    return rows,methods,sources,shared.filehash(p),first//BATCH

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=["granite","olmoe"])
    p.add_argument("--look",type=int,required=True,help="Registered cumulative number of articles")
    p.add_argument("--start",type=int,help="Inclusive global batch index")
    p.add_argument("--end",type=int,help="Exclusive global batch index")
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--threads",type=int,default=2)
    v=p.parse_args()
    rows,methods,sources,freeze,min_batch=authorize(v.model,v.look)
    start=min_batch if v.start is None else v.start
    end=v.look//BATCH if v.end is None else v.end
    if not min_batch<=start<end<=v.look//BATCH or v.threads<1 or v.stride<1:raise ValueError("Invalid frozen batch range or thread count")
    dest=HERE/"results"/v.model
    dest.mkdir(parents=True,exist_ok=True)
    net=None
    for i in range(start,end,v.stride):
        out=dest/f"batch{i:05}.json"
        lockname=digest(str(out))
        with (Path(tempfile.gettempdir())/f"rect7-{lockname}.lock").open("a") as handle:
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX)
            docs=rows[i*BATCH:(i+1)*BATCH]
            fields=dict(model=v.model,batch=i,look=v.look,input_sha256=digest(docs),freeze_sha256=freeze,
                        sources=sources,methods={m.name:m.spec() for m in methods})
            if out.exists():
                previous=shared.read(out)
                assert all(previous[k]==val for k,val in fields.items())
                assert set(previous["arms"])==set(fields["methods"]) and all(
                    [r["id"] for r in rs]==[d["id"] for d in docs] for rs in previous["arms"].values())
                continue
            if net is None:net=load(v.model,v.threads)
            tic=perf_counter()
            arms,tag=score(net,v.model,docs,methods)
            shared.write(out,fields|dict(arms=arms,input_batch_tag=tag,elapsed_seconds=perf_counter()-tic))
            # During an interim cohort print progress only.
            print(f"{v.model} completed batch {i}, {len(docs)} articles, {len(arms)} arms",flush=True)


if __name__=="__main__":
    main()
