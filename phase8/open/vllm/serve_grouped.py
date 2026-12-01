"""Plan or launch an eager grouped fake-communication quality evaluation on an existing 8-GPU host."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]

def main():
    p=argparse.ArgumentParser();p.add_argument("--model",required=True,choices=["olmoe","granite"])
    p.add_argument("--weights",required=True,type=Path);p.add_argument("--role",choices=["finalist","ordinary","primary","reference"],default="finalist")
    p.add_argument("--port",type=int,default=8000);p.add_argument("--launch",action="store_true");a=p.parse_args()
    cmd=[sys.executable,"-m","vllm.entrypoints.cli.main","serve",str(a.weights.resolve()),"--served-model-name","rectification-eval",
         "--worker-cls","grouped_worker.Worker","--data-parallel-size","8","--tensor-parallel-size","1","--enable-expert-parallel",
         "--all2all-backend","allgather_reducescatter","--expert-placement-strategy","linear","--moe-backend","triton","--enforce-eager",
         "--dtype","bfloat16","--host","127.0.0.1","--port",str(a.port)]
    settings=dict(RECT8_GROUP_ROOT=str(ROOT),RECT8_GROUP_MODEL=a.model,RECT8_GROUP_ROLE=a.role,HF_HUB_OFFLINE="1")
    if not a.launch:
        print(json.dumps(dict(mode="grouped quality simulation",environment=settings,argv=cmd),indent=2));return
    import torch
    if version("vllm").split("+")[0]!="0.24.0" or torch.cuda.device_count()!=8:
        raise SystemExit("Expose exactly eight local CUDA devices and install vLLM 0.24.0")
    if not a.weights.is_dir():raise SystemExit("Supply a local model directory")
    env=os.environ.copy();env.update(settings,PYTHONPATH=os.pathsep.join([str(HERE),env.get("PYTHONPATH","")]))
    os.execve(sys.executable,cmd,env)
if __name__=="__main__":main()
