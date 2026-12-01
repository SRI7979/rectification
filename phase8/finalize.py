"""Build the terminal tables, paper, independent checks and distributable repository."""
import os
from pathlib import Path
import subprocess
import sys
H=Path(__file__).resolve().parent
def main():
    if not all((H/"results"/(k+".json")).exists() for k in ("confirm","robust")):
        raise SystemExit("Both registered panels and all post-confirmation panels must be complete")
    env=os.environ|dict(PYTHONDONTWRITEBYTECODE="1",TOKENIZERS_PARALLELISM="false",VECLIB_MAXIMUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MPLBACKEND="Agg")
    def run(*cmd):
        subprocess.run([sys.executable,"-B",*map(str,cmd)],cwd=H.parent,check=True,env=env)
    run(H/"audit_stats.py")
    run(H/"paper/figures.py")
    for s in ("confirm","robust"):run(H/"paper/detail.py",s)
    run(H/"report.py")
    bundle=H/"release/rectification-v15.bundle"
    run(H/"open/gitrelease.py",bundle)
    run(H/"open/release_check.py")
    print("Paper, independent checks and cloneable repository complete.",flush=True)
if __name__=="__main__":main()
