"""Verify pinned upstream entry points and optionally run one isolated vendor benchmark."""
import argparse
import ast
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys

UPSTREAM={
    "deepep":dict(repo="deepseek-ai/DeepEP",rev="091d508330867de3e77c00c2c1afda14bb6e1219",
        entry="tests/ep/test_ep.py",module="deep_ep",hashes={
            "tests/ep/test_ep.py":"c7a8c718039a54e62c6e5e7280912527cef69703fbaf4334aaa318e87d956941",
            "deep_ep/utils/envs.py":"274bc243a24d214b107d24d496264baf879c69058b39eb4199acdcb4988a54af",
            "README.md":"6407ce49a752acbd4f2f81d2c1455459875efb8a2293b1a26bad2e6e182e52f9"}),
    "flux":dict(repo="bytedance/flux",rev="19831ca2d820e3e782ed1d15d8b52d0898b78b26",module="flux",
        entry="test/python/moe_gather_rs/test_moe_gather_rs.py",hashes={
            "test/python/moe_gather_rs/test_moe_gather_rs.py":"f01f2636c153312a035d977b2d42af560417b6f533abdd021daa7a8b17b30596",
            "python/flux/testing/utils.py":"73381f25af20a54c4aa4c0e1ee3932bd7006c8c5eff472972bf4187843a59593",
            "launch.sh":"324a6ad4b3d813f62e6b975dd3b3a4af911de1e23dafe2261f97a7ce030d2849",
            "README.md":"674e2aa7e392ab663e162a703fe496f7a20c52d55fa9e4af64f84a1e1156491e"})
}
def capture(argv,cwd=None):
    return subprocess.run(argv,check=True,text=True,capture_output=True,cwd=cwd).stdout.strip()
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()
def declared_options(source):
    return {arg.value for node in ast.walk(ast.parse(source)) if isinstance(node,ast.Call)
            and isinstance(node.func,ast.Attribute) and node.func.attr=="add_argument"
            for arg in node.args if isinstance(arg,ast.Constant) and isinstance(arg.value,str) and arg.value.startswith("-")}
def verify_source(root,up):
    head=capture(["git","rev-parse","HEAD"],root)
    if head!=up["rev"]:raise RuntimeError(f"Checkout is {head}, expected {up['rev']}.")
    for p,v in up["hashes"].items():
        if sha(root/p)!=v:raise RuntimeError(f"Upstream source digest differs for {p}")
    return declared_options((root/up["entry"]).read_text())
def build(args):
    vendor=args.vendor;up=UPSTREAM[vendor];root=args.checkout.resolve();r=args.ranks;n=args.tokens_per_rank
    declared=verify_source(root,up)
    if n<1:raise ValueError("tokens-per-rank must be at least 1")
    if vendor=="deepep":
        h,k,e={"olmoe":(2048,8,64),"granite":(1024,8,32),"synthetic":(7168,6,256)}[args.shape]
        params=["--num-processes",str(r),"--num-tokens",str(n),"--hidden",str(h),"--num-topk",str(k),
                "--num-experts",str(e),"--ignore-local-traffic"]
        if args.modes=="quick":params.extend(["--fp8-dispatch-only","--test-first-only"])
        cmd=[sys.executable,up["entry"]]
        env=dict(MASTER_ADDR="127.0.0.1",MASTER_PORT=str(args.port),WORLD_SIZE="1",RANK="0")
        scope="Synthetic dispatch/combine and NCCL reference. num_tokens on rank j=max(1,requested-j). BF16 return inputs."
    else:
        # Upstream restricts M to expanded global slots and K must be divisible by world size.
        if args.shape!="synthetic" or args.modes!="quick":raise ValueError("FLUX supports --shape synthetic --modes quick in this wrapper.")
        k=5
        params=["-E",str(r),"-T","1","-M",str(n*r*k),"-N","5120","-K","5120","-G","32","--topk",str(k),
                "--iters","30","--warmup_iters","10","--dtype","bfloat16","--dist","random"]
        cmd=[sys.executable,"-m","torch.distributed.run","--nnodes","1","--nproc-per-node",str(r),"--master-addr","127.0.0.1","--master-port",str(args.port),up["entry"]]
        env=dict(FLUX_LOG_TO_RDS="0",NVSHMEM_BOOTSTRAP="UID",NVSHMEM_DISABLE_CUDA_VMM="1",CUDA_DEVICE_MAX_CONNECTIONS=os.getenv("CUDA_DEVICE_MAX_CONNECTIONS","1"),CUDA_MODULE_LOADING="LAZY")
        scope="Synthetic 5120x5120 grouped GEMM + top-k gather/reduce-scatter. Same-input vendor Torch reference. BF16."
    unknown=set(x for x in params if x.startswith("-"))-declared
    if unknown:raise RuntimeError(f"Options absent from pinned upstream argparse source: {unknown}")
    return cmd+params,env,scope
def version(s):
    return tuple(map(int,re.match(r"(\d+)\.(\d+)(?:\.(\d+))?",s).groups(default="0")))
def hardware(args):
    import torch
    if platform.system()!="Linux" or not torch.cuda.is_available() or not torch.distributed.is_nccl_available():
        raise RuntimeError("Linux, physical CUDA GPUs and NCCL are required to run the selected native benchmark.")
    if torch.cuda.device_count()<args.ranks:raise RuntimeError("Insufficient visible physical GPUs.")
    ver=torch.cuda.nccl.version();names=[torch.cuda.get_device_name(i) for i in range(args.ranks)]
    caps=[torch.cuda.get_device_capability(i) for i in range(args.ranks)]
    peer=[[True if i==j else torch.cuda.can_device_access_peer(i,j) for j in range(args.ranks)] for i in range(args.ranks)]
    topo=capture(["nvidia-smi","topo","-m"]);listing=capture(["nvidia-smi","-L"])
    if args.vendor=="deepep":
        nvcc=capture(["nvcc","--version"])
        v=re.search(r"release (\d+)\.(\d+)",nvcc)
        if min(caps)<(9,0) or version(torch.__version__)<(2,10,0) or tuple(ver)<(2,32,3) or not v or tuple(map(int,v.groups()))<(13,1):
            raise RuntimeError("This DeepEP revision requires Hopper+, CUDA toolkit 13.1+, Torch 2.10+ and NCCL 2.32.3+.")
        if not all(all(x) for x in peer) or not args.verified_nvlink:
            raise RuntimeError("DeepEP requires intranode NVLink. Inspect selected GPU topology and supply --verified-nvlink only after checking.")
    up=UPSTREAM[args.vendor];module=importlib.import_module(up["module"])
    def binary_file(m):
        f=Path(m.__file__).resolve();return dict(path=str(f),sha256=sha(f))
    bindings={n:binary_file(m) for n,m in list(sys.modules.items()) if getattr(m,"__file__",None) and str(m.__file__).endswith(".so") and ("flux" in n.lower() or "deep_ep" in n.lower())}
    return dict(torch=str(torch.__version__),compiled_cuda=torch.version.cuda,nccl=ver,selected_gpu_names=names,capabilities=caps,
                cuda_visible_devices=os.getenv("CUDA_VISIBLE_DEVICES"),p2p=peer,topology=topo,gpus=listing,
                module=binary_file(module),loaded_vendor_native_extensions=bindings)
def main():
    p=argparse.ArgumentParser();p.add_argument("vendor",choices=UPSTREAM);p.add_argument("--checkout",required=True,type=Path)
    p.add_argument("--ranks",type=int,choices=(2,4,8),default=2);p.add_argument("--tokens-per-rank",type=int,default=256)
    p.add_argument("--shape",choices=("synthetic","olmoe","granite"),default="synthetic");p.add_argument("--modes",choices=("quick","all"),default="quick")
    p.add_argument("--port",type=int,default=29461);p.add_argument("--verified-nvlink",action="store_true")
    p.add_argument("--run",action="store_true");p.add_argument("--output",type=Path);a=p.parse_args()
    if not 1024<=a.port<=65535:p.error("port must be in 1024..65535")
    cmd,env,scope=build(a);up=UPSTREAM[a.vendor];root=a.checkout.resolve()
    manifest=dict(vendor=a.vendor,upstream=up['repo'],pinned_commit=up['rev'],source_sha256=up['hashes'],working_directory=str(root),
                  command=cmd,environment_overrides=env,scope=scope,mode="verified dry run")
    if not a.run:print(json.dumps(manifest,indent=2));return
    if not a.output:p.error("Set --output to a fresh raw-run directory.")
    output=a.output.resolve()
    if output.exists():raise FileExistsError(output)
    manifest['physical_preflight']=hardware(a)
    if subprocess.run(["git","diff","--quiet","HEAD","--"],cwd=root).returncode:raise RuntimeError("Tracked upstream files have local edits.")
    submodules=capture(["git","submodule","status","--recursive"],root)
    if any(line.startswith(("-","+","U")) for line in submodules.splitlines()):raise RuntimeError("Initialize all pinned upstream submodules before a benchmark.")
    manifest['submodule_status']=submodules
    output.mkdir(parents=True)
    manifest['mode']="started"
    def save(): (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save()
    print('Running',shlex.join(cmd),flush=True)
    with (output/'raw.log').open('x') as log:
        rc=subprocess.run(cmd,cwd=root,env=os.environ|env,stdout=log,stderr=subprocess.STDOUT).returncode
    manifest.update(mode="finished" if rc==0 else "failed",exit_code=rc,log_sha256=sha(output/'raw.log'));save()
    if rc:raise SystemExit(rc)
if __name__=="__main__":main()
