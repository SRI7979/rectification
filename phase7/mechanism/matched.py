"""Exploratory development-only six-way matched codec experiment for the bit-width model."""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"phase7/frontier"))
from model import GROUPED,JOINT,Method,load,score,shared


class Unrotated(Method):
    @property
    def codec(self):
        return replace(super().codec,rot=0)


def run(m,threads):
    looks=sorted((ROOT/"phase7/design/looks").glob("look*.json"))
    if not looks or not shared.read(looks[-1])["stop"]:
        raise RuntimeError("Wait for the fixed local frontier decision")
    variants=[Unrotated(f"fp8_{key}{b}","fp8",b,"shared32" if key=="pred" else "",False)
              for b in (2,3,4) for key in ("ordinary","pred")]
    methods=[GROUPED,JOINT,*variants]
    net=None
    for j in range(3):
        archived=ROOT/"phase6/sideinfo/results"/(("" if m=="olmoe" else "granite-")+f"dev-{j}.json")
        old=shared.read(archived)
        docs=(shared.read(ROOT/"phase4/results/dev.json")["items"][4*j:4*j+4] if m=="olmoe" else old["items"])
        dest=HERE/"matched"/m/f"batch{j:02d}.json"
        identity=dict(model=m,dev_source=shared.filehash(archived),program=shared.filehash(__file__),
                      operator=shared.filehash(ROOT/"phase7/frontier/model.py"),arms={a.name:a.spec() for a in methods})
        if dest.exists():
            assert shared.read(dest)["identity"]==identity
            continue
        if net is None:net=load(m,threads)
        results,tag=score(net,m,docs,methods)
        for name in (GROUPED.name,JOINT.name):
            for row,ref in zip(results[name],old["rows"][name]["items"]):
                for k in ("id","tokens","correct","nll_sum","dispatch_bytes","return_bytes","messages"):
                    assert row[k]==ref[k],(name,k)
        shared.write(dest,dict(identity=identity,input_tag=tag,rows=results))
        print(m,j,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model",choices=["olmoe","granite"])
    p.add_argument("--threads",type=int,default=2)
    a=p.parse_args();run(a.model,a.threads)
