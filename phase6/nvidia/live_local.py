"""Run small, fully sharded quality/shadow checks on two CPU processes."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
p=argparse.ArgumentParser()
p.add_argument("model",choices=("olmoe","granite"))
p.add_argument("--checkpoint",type=Path,required=True)
p.add_argument("--output",type=Path,required=True)
a=p.parse_args()
out=a.output.resolve()
if out.exists() and any(out.iterdir()):raise ValueError("Choose a fresh destination")
env=os.environ|dict(PYTHONDONTWRITEBYTECODE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="1",GRANITE_THREADS="1")
if sys.platform=="darwin":env.setdefault("GLOO_SOCKET_IFNAME","lo0")
gate=HERE/("eligible_gloo2.json" if a.model=="olmoe" else "eligible_gloogranite.json")
roles=["grouped_bf16","rotated2","p3_ordinary","shared32_p3_stateless","fit4_ordinary","shared32_fit4_single","shared32_single_owner"]
if a.model=="granite":roles+=["fit3_ordinary","shared32_fit3_single"]
assert set(roles)<=set(json.loads(gate.read_text())["cases"])
with socket.socket() as sock:
    sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
prefix=[sys.executable,"-B"]
subprocess.run(prefix+["-m","torch.distributed.run","--nnodes=1","--node-rank=0","--master-addr=127.0.0.1",f"--master-port={port}",
    "--nproc-per-node=2",str(HERE/"live_shadow.py"),"live","--architecture",a.model,"--backend","gloo","--checkpoint",str(a.checkpoint.resolve()),
    "--documents",str(HERE/"workloads.json"),"--prompt","8","--batch-per-rank","1","--generate","2","--mode","quality","--out",str(out),
    "--gate",str(gate),"--candidate",*roles],check=True,cwd=ROOT,env=env)
subprocess.run(prefix+[str(HERE/"live_shadow.py"),"verify",str(out),str(out/"eligible.json")],check=True,cwd=ROOT,env=env)
