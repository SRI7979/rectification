"""Reproduce the four archived CPU rank-isolated correctness checks in a new scratch directory."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
PROFILES={"2":("olmoe",2,12,4),"4":("olmoe",4,3,4),"8":("olmoe",8,3,2),"granite":("granite",2,8,4)}
CONTROLS={"fp32_predict","zero_gain","fp32_residual"}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("--cases",nargs="+",choices=list(PROFILES),default=list(PROFILES))
    a=p.parse_args()
    out=a.output.resolve()
    out.mkdir(parents=True,exist_ok=True)
    env=os.environ|dict(PYTHONDONTWRITEBYTECODE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1")
    if sys.platform=="darwin":env.setdefault("GLOO_SOCKET_IFNAME","lo0")
    for key in a.cases:
        arch,world,n,layers=PROFILES[key];base=out/key
        base.mkdir()
        sealed=json.loads((HERE/f"full_gloo{key}.json").read_text())
        cases=[k for k in sealed["cases"] if k not in CONTROLS]
        fixture=base/"fixture";observed=base/"actual"
        pref=[sys.executable,"-B"]
        def run(args):subprocess.run(pref+[str(x) for x in args],env=env,cwd=ROOT,check=True)
        run([HERE/"adapter.py","prepare","--architecture",arch,"--world",world,"--tokens",n,"--layers",layers,"--source","portable","--out",fixture])
        with socket.socket() as s:
            s.bind(("127.0.0.1",0))
            port=s.getsockname()[1]
        run(["-m","torch.distributed.run","--nnodes=1","--node-rank=0","--master-addr=127.0.0.1",f"--master-port={port}",f"--nproc-per-node={world}",HERE/"adapter.py","trace",
             "--backend","gloo","--fixture",fixture,"--out",observed,"--candidate",*cases])
        run([HERE/"adapter.py","verify","--fixture",fixture,"--out",observed,"--report",base/"complete.json","--eligible-report",base/"eligible.json"])
        current=json.loads((base/"complete.json").read_text())
        same={k:current[k]==sealed[k] for k in ("T","H","world","layers","cases","metrics","passed")}
        print(key,same,flush=True)
        if not all(same.values()):raise SystemExit("This platform produced a different numeric replay. Both raw reports are preserved.")

if __name__=="__main__":
    main()
