"""Reproduce sealed metrics from article records or recompute frozen forwards into a new directory."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
H=Path(__file__).resolve().parent;R=H.parent
sys.path.insert(0,str(H/"design"))
from io8 import read,sha
def verify_distribution():
    index=R/"DISTRIBUTION.json"
    if index.exists():
        manifest=read(index)
        for name,value in manifest.items():
            if sha(R/name)!=value:raise ValueError(f"Distribution checksum differs: {name}")
    else:
        from io8 import historical
        print("Predecessor seal",historical(),flush=True)
    if (H/"sha256.json").exists():
        m=read(H/"sha256.json")
        for p,v in m["sha256"].items():
            if sha(H/p)!=v:raise ValueError(p)
def recompute():
    from infer import run
    for s in ("confirm","robust"):run(s)
    for m in ("olmoe","granite"):
        r=read(H/"results/confirm.json")["models"][m]
        print(m,r["roles"],{k:v["passed"] for k,v in r["endpoints"].items()})
def score(stage,model,target):
    table=H/"design/methods"/(model+".json");doc=H/"design/inputs"/(model+"-confirm.json" if stage=="confirm" else "robust.json")
    width=8 if stage=="confirm" else 1
    env=os.environ|dict(PYTHONDONTWRITEBYTECODE="1",TOKENIZERS_PARALLELISM="false",GRANITE_THREADS="2")
    command=[sys.executable,"-B",str(H/"codec/pool.py"),"--workers",str(2 if stage=="confirm" else 1),"--stage",stage,"--model",model,
        "--docs",str(doc),"--methods",str(table),"--release",str(H/"design"/(stage+"-lock.json")),"--batch-size",str(width),
        "--output",str(target/stage/model)]
    if sys.platform=="darwin":command=["/usr/bin/caffeinate","-i",*command]
    subprocess.run(command,env=env,check=True)
    for f in sorted((H/"codec/results"/stage/model).glob("batch*.json")):
        new=read(target/stage/model/f.name);old=read(f)
        if new["arms"]!=old["arms"]:raise ValueError(f"Per-article values differ in {stage}/{model}/{f.name}. Compare precision and library versions.")
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("action",nargs="?",choices=["audit","rescore"],default="audit")
    ap.add_argument("--out",type=Path);ap.add_argument("--model",choices=["olmoe","granite"]);a=ap.parse_args()
    if a.action=="rescore":
        if a.out is None:ap.error("Supply a separate output directory with --out")
        dest=a.out.resolve()
        if dest==R or R in dest.parents:ap.error("Place new run output outside the study tree")
        for s in ("confirm","robust"):
            for m in ([a.model] if a.model else ("olmoe","granite")):score(s,m,dest)
    verify_distribution();recompute()
if __name__=="__main__":main()
