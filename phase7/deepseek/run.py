"""One command on an already allocated node. The supervisor never creates or purchases an allocation."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time

from selection import HERE, ROOT, analyze, read, sha, specification


def write(path,data):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    os.replace(temp,path)


def main():
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled for model parity and source validation")
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--session-dir",type=Path,required=True)
    ap.add_argument("--checkpoint",type=Path,help="Existing checkpoint area or pinned metadata directory")
    ap.add_argument("--max-minutes",type=float,required=True)
    ap.add_argument("--probe",action="store_true",help="Random-weight CPU operator check, small source files only")
    ap.add_argument("--cpu-threads",type=int,default=4)
    a=ap.parse_args()
    if a.max_minutes<=0 or a.cpu_threads<1:ap.error("Positive limits required")
    deadline=time()+60*a.max_minutes
    output=a.session_dir.resolve()
    checkpoint=(a.checkpoint or output/"checkpoint").resolve()
    output.mkdir(parents=True,exist_ok=True)
    env=os.environ|dict(PYTHONDONTWRITEBYTECODE="1",PYTHONOPTIMIZE="0",TOKENIZERS_PARALLELISM="false",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    def call(script,*parts):
        remain=deadline-time()
        if remain<=0:raise TimeoutError("Session time exhausted")
        subprocess.run([sys.executable,"-B",str(script),*map(str,parts)],env=env,cwd=ROOT,check=True,timeout=remain)
    design=HERE.parent/"design/freeze.json"
    panel=design.parent/"panel_deepseek.json"
    extra=[]
    if a.probe:
        extra=["--probe"]
    else:
        decisions=sorted((design.parent/"looks").glob("look*.json"))
        if not decisions or not read(decisions[-1])["stop"]:
            ap.error("WP1 has no terminal decision. No checkpoint download or GPU work was attempted.")
        decision=decisions[-1]
        spec=specification(design,decision,panel)
        import torch
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.get_device_properties(0).total_memory<44*2**30:
            ap.error("The pretrained session requires an already allocated BF16-capable 48–80 GB GPU")
        print("Frozen winner",spec["winner"],"articles",len(spec["items"]),flush=True)
        extra=["--design",design,"--decision",decision,"--panel",panel]
    dest=output/("probe" if a.probe else "pretrained")
    runtime=dict(started_utc=datetime.now(timezone.utc).isoformat(),max_minutes=a.max_minutes,probe=a.probe,
                 launcher_sha256=sha(__file__),python=sys.version,checkpoint=str(checkpoint))
    runtime_file=output/("run-"+str(time()).replace(".","-")+".json")
    write(runtime_file,runtime)
    try:
        files=read(ROOT/"phase6/deepseek/manifest.json")
        needed=[k for k,v in files.items() if isinstance(v,list)]
        if not a.probe:needed+=list(files["shards"])+list(files["tokenizer_and_generation_files"])
        if not all((checkpoint/k).is_file() for k in needed):
            call(ROOT/"phase6/deepseek/fetch.py",checkpoint,*([] if a.probe else ["--weights"]))
        call(HERE/"replicate.py","--checkpoint",checkpoint,"--output",dest,"--deadline",deadline,
             "--cpu-threads",a.cpu_threads,*extra)
        if not a.probe:
            summary=analyze(dest,design,decision,panel)
            write(dest/"inference.json",summary)
            print("Third-architecture gate",summary["replicated"],flush=True)
        runtime["complete"]=True
    finally:
        runtime["finished_utc"]=datetime.now(timezone.utc).isoformat()
        runtime.setdefault("complete",False)
        write(runtime_file,runtime)

if __name__=="__main__":main()
