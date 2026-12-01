"""Plan (default) or launch the pinned official ModelOpt quality-simulation server."""
import argparse
from importlib.metadata import version
from importlib.util import find_spec
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
REV="24d69646c08f8dcb78d24dab5f8f3ab312c66b0b"
HERE=Path(__file__).resolve().parent
def command(checkout,model,port,devices):
    launcher=checkout/"examples/vllm_serve/vllm_serve_fakequant.py"
    return [sys.executable,str(launcher),str(model),"--served-model-name","rectification-eval",
            "--data-parallel-size",str(devices),"--enable-expert-parallel","--moe-backend","auto",
            "--host","127.0.0.1","--port",str(port)]
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--checkout",required=True,type=Path);ap.add_argument("--model",required=True,type=Path)
    ap.add_argument("--port",type=int,default=8000);ap.add_argument("--devices",type=int,default=8);ap.add_argument("--launch",action="store_true")
    a=ap.parse_args();co=a.checkout.resolve();cmd=command(co,a.model.resolve(),a.port,a.devices)
    recipe=str(HERE/"joint_nvfp4.yaml")
    if not a.launch:
        print(json.dumps(dict(mode="quality simulation",revision=REV,RECIPE_PATH=recipe,argv=cmd),indent=2));return
    rev=subprocess.check_output(["git","-C",str(co),"rev-parse","HEAD"],text=True).strip()
    if rev!=REV:raise SystemExit("Use the documented Model Optimizer checkout")
    if version("vllm").split("+")[0]!="0.24.0":
        raise SystemExit("Install the documented vLLM version")
    module_path=Path("modelopt/torch/quantization/plugins/vllm.py")
    spec=find_spec("modelopt")
    installed=[Path(root)/Path(*module_path.parts[1:]) for root in (spec.submodule_search_locations or [])] if spec else []
    installed=next((f for f in installed if f.is_file()),None)
    if not installed or hashlib.sha256(installed.read_bytes()).digest()!=hashlib.sha256((co/module_path).read_bytes()).digest():
        raise SystemExit("Install the Model Optimizer plugin from the pinned checkout")
    import torch
    if a.devices<2 or torch.cuda.device_count()<a.devices:raise SystemExit("Expert parallelism requires accessible local CUDA devices")
    if not a.model.is_dir():raise SystemExit("Supply a local model directory")
    env=os.environ.copy()
    for key in ("QUANT_CFG","KV_QUANT_CFG","QUANT_FILE_PATH","MODELOPT_STATE_PATH"):env.pop(key,None)
    env.update(RECIPE_PATH=recipe,HF_HUB_OFFLINE="1")
    os.execve(sys.executable,cmd,env)
if __name__=="__main__":main()
