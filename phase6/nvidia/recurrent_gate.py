"""Untimed, width-specific high-rate eligibility on one physical device or the host translation."""
import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

import rate_bench as rate
from adapter import dist_runner, register, shared
from device_codec import P5, build_id, sha


def frames(arch, layers, limit, dev):
    width,experts={"granite":(1024,32),"olmoe":(2048,64)}[arch]
    base=P5/"dist/fixtures"/arch
    archive=base.with_suffix(".safetensors")
    digest=sha(archive)
    assert json.loads(base.with_suffix(".json").read_text())["capture_sha256"]==digest
    data=load_file(str(archive))
    a,b=[rate.frame(data,i,experts) for i in layers]
    assert a["h"].shape==b["h"].shape and a["h"].shape[1]==width
    w=rate.WORLD
    keys=a["active"]
    keys=keys[(keys%w!=keys//w%w)&torch.isin(keys,b["active"])]
    assert len(keys)>0 and len(keys.unique())==len(keys)
    stride=((len(a["h"])+w-1)//w)*w
    n=min(len(keys),limit) if limit else len(keys)
    fs=[rate.materialize(f,keys,n,stride,arch,l,dev) for f,l in zip((a,b),layers)]
    return fs,dict(layers=layers,tested_pairs=n,capture=digest,weights=[sha(shared.weight_path(arch,l)) for l in layers])


def device_identity(args,dev,width):
    if dev.type=="cpu":
        return dict(backend="cpu",scope="host translation")
    if any(os.environ.get(k)=="1" for k in ("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE","NVIDIA_TF32_OVERRIDE")):
        raise ValueError("Disable forced TF32 before the strict codec screen")
    if not args.device_gate or not args.rank_gate:raise ValueError("Supply both physical gates")
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32=False
    gate=json.loads(args.device_gate.read_text())
    rg=json.loads(args.rank_gate.read_text())
    assert gate["passed"] and gate["source"]==build_id() and gate["backend"]==str(dev)
    props=torch.cuda.get_device_properties(dev)
    assert gate["gpu"]==props.name and gate["sm"]==[props.major,props.minor] and gate["torch"]==str(torch.__version__)
    assert rg["passed"] and rg["backend"]=="nccl" and rg["source_sha256"]==dist_runner.software("nccl")
    assert rg["H"]==width and rg["model"]==args.architecture and set(args.candidate)<=set(rg["cases"])
    rank=rg["rank_devices"][dev.index]
    assert rank["device"]==props.name and rank["capability"]==gate["sm"]
    return dict(backend=str(dev),uuid=str(props.uuid),name=props.name,rank_gate=sha(args.rank_gate),device_gate=sha(args.device_gate))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--architecture",choices=("granite","olmoe"),required=True)
    p.add_argument("--device",required=True)
    p.add_argument("--device-gate",type=Path)
    p.add_argument("--rank-gate",type=Path)
    p.add_argument("--candidate",choices=list(rate.ARMS),nargs="+",required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise ValueError("Choose a new output file")
    register()
    torch.set_num_threads(1)
    dev=torch.device(a.device)
    if dev.type!="cpu" and (dev.type!="cuda" or dev.index is None):raise ValueError("Pass cpu or an explicit cuda:N ordinal")
    width={"olmoe":2048,"granite":1024}[a.architecture]
    machine=device_identity(a,dev,width)
    checks=[]
    for pair,limit in [([0,1],2),([0,1],None),([2,3],None)]:
        fs,info=frames(a.architecture,pair,limit,dev)
        screened=rate.screen(fs,a.candidate,width,dev)
        for rows in screened.values():
            for row in rows:
                if "layer" in row:row["layer"]=pair[row["layer"]]
        checks.append(info|dict(arms=screened))
    good=[name for name in a.candidate if all(row["strict_layer_pass"] for panel in checks for row in panel["arms"][name])]
    output=dict(architecture=a.architecture,width=width,machine=machine,checks=checks,eligible=good,
                rejected=[k for k in a.candidate if k not in good],source=sha(__file__),rate_source=sha(rate.__file__),codec=build_id())
    shared.save_json(a.output,output)
    print(f"{a.architecture} {dev} eligible {good}",flush=True)


if __name__=="__main__":main()
