"""Check a clean Git clone and run the public evaluator with a real short prompt on each checkpoint."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
H=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(H/"design"))
from io8 import read,sha,lock
def main():
    bundle=H/"release/rectification-v15.bundle"
    env=os.environ|dict(PYTHONDONTWRITEBYTECODE="1",TOKENIZERS_PARALLELISM="false",VECLIB_MAXIMUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
    check={}
    with tempfile.TemporaryDirectory(prefix="rectification-public-qa-") as tmp:
        temp=Path(tmp);clone=temp/"repo";subprocess.run(["git","clone","-q",str(bundle),str(clone)],check=True,env=env)
        index=read(clone/"DISTRIBUTION.json");assert all(sha(clone/p)==v for p,v in index.items())
        commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=clone,text=True).strip()
        prompt=dict(id="public-release-smoke",text="Each token selects a small group of experts. The router assigns a weight to every selected expert.")
        inp=temp/"docs.jsonl";inp.write_text(json.dumps(prompt)+"\n")
        subprocess.run([sys.executable,"-B","phase8/reproduce.py"],cwd=clone,env=env,check=True)
        for m in ("olmoe","granite"):
            out=temp/(m+".json")
            subprocess.run([sys.executable,"-B","phase8/open/evaluate.py","--model",m,"--texts",str(inp),"--output",str(out)],cwd=clone,env=env,check=True)
            s=read(out);assert s["articles"]==1 and s["targets"]>1 and math.isfinite(s["nll"]) and s["bytes_per_target"]>0
            check[m]={k:s[k] for k in ("method","targets","nll","accuracy","bytes_per_target","revision")}
        status=subprocess.check_output(["git","status","--porcelain"],cwd=clone,text=True)
        assert not status
    lock(H/"results/release_check.json",dict(bundle_sha256=sha(bundle),commit=commit,hashed_paths=len(index),
         clean_after_replay=True,paired_results_rebuilt=True,smoke_input=prompt,full_forward_smokes=check))
if __name__=="__main__":main()
