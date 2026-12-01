"""Phase 4 paths and read-only access to historical code and records."""
import os
import sys
from pathlib import Path
import json
import hashlib
sys.dont_write_bytecode=True
HERE4=Path(__file__).resolve().parent
ROOT4=HERE4.parent
P3=ROOT4/"phase3"
RESULT=Path(os.environ.get("PHASE4_RESULTS",HERE4/"results"))
CACHE4=Path(os.environ.get("RECT_CACHE",Path.home()/"Library/Caches/errorledger-olmoe"))
sys.path.insert(0,str(P3))
from common import save,read,locked,filehash,seed_model,runner,V1

def prior_manifest():
    prior=read(P3/"baseline.sha256.json")
    prior.update({"phase3/"+k:v for k,v in read(P3/"source_results.sha256.json")["sha256"].items()})
    prior["phase3/source_results.sha256.json"]=filehash(P3/"source_results.sha256.json")
    for k,v in prior.items():
        if filehash(ROOT4/k)!=v:raise ValueError(f"Historical artifact changed: {k}")
    return prior
