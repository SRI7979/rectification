"""Read local capability metadata without initiating cloud sessions or inspecting credentials."""
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
import torch

def command(*args):
    p=subprocess.run(args,capture_output=True,text=True,check=False)
    return p.stdout.strip() if p.returncode==0 else None
def main():
    profile=json.loads(command("system_profiler","-json","SPHardwareDataType","SPDisplaysDataType"))
    gpu=profile["SPDisplaysDataType"][0];cpu=profile["SPHardwareDataType"][0]
    tools={k:shutil.which(k) for k in "nvcc nvidia-smi nsys ncu mpirun sinfo squeue kubectl kaggle modal gcloud aws docker clang++".split()}
    for name in ("metal","xctrace"):tools[name]=command("xcrun","-f",name)
    marker_names=("SLURM_JOB_ID","SLURM_JOB_GPUS","KAGGLE_KERNEL_RUN_TYPE","COLAB_RELEASE_TAG","CUDA_VISIBLE_DEVICES","NVIDIA_VISIBLE_DEVICES","PBS_JOBID")
    root=Path(__file__).resolve().parent
    info=dict(os=platform.platform(),python=sys.version.split()[0],torch=str(torch.__version__),machine=cpu["machine_name"],chip=cpu["chip_type"],
              cpu_cores=int(command("sysctl","-n","hw.ncpu")),memory_bytes=int(command("sysctl","-n","hw.memsize")),
              gpu=gpu["sppci_model"],gpu_cores=int(gpu["sppci_cores"]),gpu_count=len(profile["SPDisplaysDataType"]),
              metal_family=gpu["spdisplays_mtlgpufamilysupport"],mps=torch.backends.mps.is_available(),
              torch_cuda=torch.version.cuda,cuda_devices=torch.cuda.device_count(),triton=bool(importlib.util.find_spec("triton")),
              nccl=torch.distributed.is_nccl_available(),gloo=torch.distributed.is_gloo_available(),tools=tools,
              configured_ssh_hosts_file=(Path.home()/".ssh/config").is_file(),scheduler_markers_present=[s for s in marker_names if s in os.environ],
              metal_counter_sets=["timestamp"],metal_counter_source="Enumerated through MTLDevice.counterSets in metal/runtime.mm")
    (root/"results/hardware.json").write_text(json.dumps(info,indent=2)+"\n")
if __name__=="__main__":main()
