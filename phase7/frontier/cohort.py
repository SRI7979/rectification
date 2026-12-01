"""Resume frozen WP1 group-sequential collection, releasing each checkpoint before the next."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
DESIGN=HERE.parent/"design"
ROOT=HERE.parents[1]

def read(path):return json.loads(path.read_text())

def launch():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--through",type=int,help="Return after a specified registered look")
    a=ap.parse_args()
    if not 1<=a.workers<=4 or a.threads<1:ap.error("Invalid CPU resources")
    f=DESIGN/"freeze.json";lock=read(f);identity=hashlib.sha256(f.read_bytes()).hexdigest()
    looks=lock["looks"]
    if a.through and a.through not in looks:ap.error("Select a registered sample size")
    env=os.environ|{"PYTHONDONTWRITEBYTECODE":"1","TOKENIZERS_PARALLELISM":"false","GRANITE_THREADS":str(a.threads),"OMP_NUM_THREADS":str(a.threads),"OPENBLAS_NUM_THREADS":"1"}
    lockpath=Path(tempfile.gettempdir())/("rectification-wp1-"+identity+".lock")
    with lockpath.open("a+") as marker:
        fcntl.flock(marker,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # Recheck mmap-backed artifacts on this host rather than trusting names in
        # the model cache. The Phase 6 verifier is imported as a read-only function.
        sys.path.insert(0,str(ROOT/"phase6/quality"))
        from checkpoints import verify
        caches={"olmoe":Path(os.environ.get("RECT_CACHE",Path.home()/"Library/Caches/errorledger-olmoe")),
                "granite":Path.home()/"Library/Caches/rectification-granite-1b"}
        receipt={m:verify(m,path) for m,path in caches.items()}
        assert receipt==read(ROOT/"phase6/quality/results/checkpoints.json")
        audit=HERE/"checks"/"checkpoints.json"
        if audit.exists():assert read(audit)==receipt
        else:
            with audit.open("x") as f:json.dump(receipt,f,indent=2);f.write("\n")
        prior=None
        for j,n in enumerate(looks):
            out=DESIGN/"looks"/f"look{n:05}.json"
            if not out.exists():
                start=looks[j-1]//8 if j else 0
                end=n//8
                for model in ["olmoe","granite"]:
                    if prior is not None and not prior["required_arms"][model]:continue
                    workers=min(a.workers,end-start)
                    jobs=[]
                    try:
                        for ix in range(workers):
                            cmd=[sys.executable,"-B",str(HERE/"run.py"),model,"--look",str(n),
                                 "--start",str(start+ix),"--end",str(end),"--stride",str(workers),"--threads",str(a.threads)]
                            jobs.append(subprocess.Popen(cmd,env=env,cwd=ROOT))
                        status=[p.wait() for p in jobs]
                        if any(status):raise RuntimeError(f"{model} cohort returned {status}")
                    finally:
                        for p in jobs:
                            if p.poll() is None:p.terminate()
                        for p in jobs:p.wait()
                subprocess.run([sys.executable,"-B",str(DESIGN/"infer.py"),"--n",str(n),"--record"],cwd=ROOT,env=env,check=True)
            prior=read(out)
            assert prior["freeze_sha256"]==identity and (prior["stop"] or prior["next_look"]==looks[j+1])
            print(f"WP1 look {n} · {prior['outcome']}",flush=True)
            if prior["stop"] or a.through==n:return

if __name__=="__main__":launch()
