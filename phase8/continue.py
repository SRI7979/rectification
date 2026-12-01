"""Resume the frozen local study after a client restart, keeping confirmation before robustness."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
H=Path(__file__).resolve().parent
def run(script,*args):
    subprocess.run([sys.executable,"-B",str(H/script),*map(str,args)],check=True,
                   env=os.environ|{"PYTHONDONTWRITEBYTECODE":"1","TOKENIZERS_PARALLELISM":"false"})
def complete(model):
    expected={"olmoe":192,"granite":256}[model]
    folder=H/"codec/results/confirm"/model
    return all((folder/f"batch{i:05d}.json").is_file() for i in range(expected))
def birth(pid):
    p=subprocess.run(["ps","-p",str(pid),"-o","lstart="],text=True,capture_output=True)
    return p.stdout.strip() if p.returncode==0 else ""
def after_confirmation(adopt):
    finished=H/"results/release_check.json"
    bundle=H/"release/rectification-v15.bundle"
    if finished.exists() and bundle.exists():
        import json
        import hashlib
        with bundle.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
        if actual==json.loads(finished.read_text())["bundle_sha256"]:
            return
    origin=birth(adopt) if adopt else ""
    while origin and birth(adopt)==origin and not all(complete(m) for m in ("olmoe","granite")):
        time.sleep(20)
    # After a frontend or worker exit, the batch identity and flock checks make resume idempotent.
    for model in ("olmoe","granite"):
        if not complete(model):
            run("codec/pool.py","--workers","2","--stage","confirm","--model",model,
                "--docs",H/"design/inputs"/(model+"-confirm.json"),"--methods",H/"design/methods"/(model+".json"),
                "--release",H/"design/confirm-lock.json","--batch-size","8","--threads","2","--output",H/"codec/results/confirm"/model)
    run("design/infer.py","confirm");print("Complete paired confirmation analysis recorded.",flush=True)
    run("design/choose.py","robust")
    for model in ("olmoe","granite"):
        run("codec/pool.py","--workers","1","--model",model,"--stage","robust","--batch-size","1","--threads","2",
            "--release",H/"design/robust-lock.json","--docs",H/"design/inputs/robust.json",
            "--methods",H/"design/methods"/(model+".json"),"--output",H/"codec/results/robust"/model)
    run("design/infer.py","robust");print("Complete descriptive robustness results recorded.",flush=True)
    run("finalize.py")
if __name__=="__main__":
    with (Path(tempfile.gettempdir())/"rectification-phase8-continuation.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ap=argparse.ArgumentParser();ap.add_argument("--adopt",type=int)
        after_confirmation(ap.parse_args().adopt)
