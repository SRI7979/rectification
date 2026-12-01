"""Broader same-source CUDA arithmetic audit on stratified OLMoE development traffic."""
import argparse
from collections import Counter
from pathlib import Path
import json
import hashlib
import numpy as np
import torch
from safetensors.torch import load_file
from cuda_check import HERE,HostCodec,CudaCodec,registry,encode4,decode4,parts4,unpacked,tight_transform
from prediction_capture import TRACE,RESULT
from prediction import grouped,weights_from_file
from prediction_fit import paths

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",choices=["cuda","host"],required=True)
    parser.add_argument("--per-layer",type=int,default=32)
    parser.add_argument("--output",type=str)
    args=parser.parse_args()
    torch.set_num_threads(1)
    if args.device=="cuda" and not torch.cuda.is_available():raise SystemExit("CUDA stress audit requires an NVIDIA device")
    device="cpu" if args.device=="host" else "cuda"
    ctor=HostCodec if args.device=="host" else CudaCodec
    methods=["fitted2","rotated2","shared32_plain","wide3_plain"]
    codecs={name:ctor(name,2048,8,device) for name in methods}
    cfg=registry()
    seed=51059
    gen=torch.Generator().manual_seed(seed)
    details=[];files={}
    for batch,layer in ((0,2),(0,7),(0,14)):
        root=TRACE/"dev"/f"batch{batch:02d}"
        path=root/f"{layer:02d}.safetensors";weights=RESULT/"models"/"shared32"/path.name
        trace_hash=hashlib.sha256(path.read_bytes()).hexdigest()
        assert trace_hash==json.loads((root/"manifest.json").read_text())["files"][path.name]
        files[str(path.relative_to(TRACE))]=trace_hash
        files[str(weights.relative_to(RESULT))]=hashlib.sha256(weights.read_bytes()).hexdigest()
        d=load_file(str(path));rows,sender,all_y=paths(d)
        take=torch.randperm(len(rows),generator=gen)[:args.per_layer]
        y=all_y[take].bfloat16().contiguous();sender=sender[take].int();rows=rows[take]
        t=d["rows"][rows].int()
        prediction=grouped(d["h"],d["experts"],d["gates"],weights_from_file(weights,"shared32"),rows,sender)
        print("batch/layer",batch,layer,"pairs",len(t),flush=True)
        for name,c in codecs.items():
            a=cfg[name];p=prediction if a.prediction else None
            e=y.float()-p if p is not None else y.float()
            ref=encode4(e,a,t.long(),sender.long(),layer)
            ref_z=decode4(ref,a,2048,layer)
            wire,local=c.encode(y.to(device),t.to(device),sender.to(device),layer,
                               prediction=p.to(device) if p is not None else None,return_local=True)
            arr=wire.cpu().numpy();z=local.cpu();part=parts4(a,2048)[0]
            assert np.array_equal(arr[:,:16],ref[:,:16])
            tight_transform(z,decode4(arr,a,2048,layer),a)
            ca=unpacked(arr[:,16:16+part],a.bits);cb=unpacked(ref[:,16:16+part],a.bits)
            dif=z.double()-ref_z.double()
            row=dict(method=name,batch=batch,layer=layer,
                     packet_rows_different=int(np.any(arr!=ref,axis=1).sum()),packets=len(arr),codes=int(ca.size),
                     codes_different=int(np.count_nonzero(ca!=cb)),parameter_bytes=int(arr[:,16+part:].size),
                     parameter_bytes_different=int(np.count_nonzero(arr[:,16+part:]!=ref[:,16+part:])),
                     direct_sse=(e.double()-z.double()).square().sum().item(),
                     frozen_direct_sse=(e.double()-ref_z.double()).square().sum().item(),
                     source_energy=e.double().square().sum().item(),reconstruction_difference_sse=dif.square().sum().item(),
                     reconstruction_difference_max_abs=dif.abs().max().item(),
                     pairs=[int(k) for k in (t*8+sender).tolist()])
            details.append(row)
            print(name,row["codes_different"],row["parameter_bytes_different"],flush=True)
    sums={}
    for name in methods:
        agg=Counter();peak=0.
        for r in details:
            if r["method"]!=name:continue
            for k,v in r.items():
                if k not in ("method","batch","layer","pairs","reconstruction_difference_max_abs"):agg[k]+=v
            peak=max(peak,r["reconstruction_difference_max_abs"])
        total=dict(agg)
        total["reconstruction_difference_max_abs"]=peak
        total["relative_direct_sse_change"]=(total["direct_sse"]-total["frozen_direct_sse"])/total["frozen_direct_sse"]
        total["reconstruction_difference_vs_signal_rms"]=(total["reconstruction_difference_sse"]/total["source_energy"])**.5
        sums[name]=total
    report=dict(device=args.device,code_sha256={str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__).resolve(),HERE/"cuda"/"returns.cu",HERE/"cuda"/"host_ops.hpp",HERE/"cuda"/"host.cpp")},scope="Single-message stateless codec arithmetic, sampled without replacement within each source shard. Does not measure downstream language-model quality.",
                seed=seed,source_hashes=files,summary=sums,layers=details)
    target=HERE/"cuda_results"/(args.device+"_stress.json") if not args.output else Path(args.output)
    target.parent.mkdir(exist_ok=True,parents=True);target.write_text(json.dumps(report,indent=2)+"\n")

if __name__=="__main__":main()
