"""Contiguous, preallocated all-to-all lower-overhead transport baselines, without codec kernels."""
from pathlib import Path
import argparse
import os
from time import perf_counter
import torch
import torch.distributed as dist
from shared import ARMS,read,save_json,packet_width,file_sha
from dist_runner import software,percentile

def main():
    a=argparse.ArgumentParser();a.add_argument("--gate",type=Path,required=True);a.add_argument("--output",type=Path,required=True)
    a.add_argument("--backend",choices=("gloo","nccl"),required=True);a.add_argument("--width",type=int,required=True)
    a.add_argument("--per-peer",nargs="+",type=int,default=[1,8,32,96,256,1024])
    a.add_argument("--warmup",type=int,default=10);a.add_argument("--reps",type=int,default=40)
    v=a.parse_args();r=int(os.environ["RANK"]);world=int(os.environ["WORLD_SIZE"])
    assert min(v.per_peer)>=1 and v.warmup>=1 and v.reps>=1
    dev=torch.device("cpu") if v.backend=="gloo" else torch.device("cuda",int(os.environ["LOCAL_RANK"]))
    gpu=dev.type=="cuda"
    if gpu:torch.cuda.set_device(dev)
    dist.init_process_group(v.backend)
    try:
        gate=read(v.gate);assert gate["passed"] and gate["world"]==world and gate["backend"]==v.backend
        assert gate["source_sha256"]==software(v.backend) and gate["H"]==v.width
        if gpu:assert torch.cuda.get_device_name(dev)==gate["rank_devices"][r]["device"]
        case=[("raw_contiguous_bf16",v.width,torch.bfloat16)]
        for name in ("grouped_bf16","fitted2","wide3_plain"):
            case.append((name,packet_width(ARMS[name],v.width),torch.uint8))
        rows=[]
        for n in v.per_peer:
            for load in ("balanced","skew_hot_rank0"):
                def rows_for(sender,receiver):
                    if sender==receiver:return 0
                    if load=="balanced":return n
                    return n*(world-1) if receiver==(0 if sender else 1) else 0
                ns=[rows_for(r,k) for k in range(world)];nr=[rows_for(k,r) for k in range(world)]
                for label,ww,dtype in case:
                    x=torch.full((sum(ns),ww),r+1,device=dev,dtype=dtype)
                    out=x.new_empty((sum(nr),ww));local=[]
                    for i in range(v.reps+v.warmup):
                        dist.barrier()
                        if gpu:torch.cuda.synchronize()
                        if gpu:
                            left=torch.cuda.Event(enable_timing=True);right=torch.cuda.Event(enable_timing=True);left.record()
                        t=perf_counter();dist.all_to_all_single(out,x,output_split_sizes=nr,input_split_sizes=ns)
                        if gpu:right.record();right.synchronize()
                        local.append([(perf_counter()-t)*1e6,left.elapsed_time(right)*1e3 if gpu else 0.])
                    # Verify all source ranges and sentinels outside measurement.
                    offset=0
                    for source,amount in enumerate(nr):
                        assert (out[offset:offset+amount]==source+1).all();offset+=amount
                    vls=torch.tensor(local,device=dev,dtype=torch.float64);dist.all_reduce(vls,op=dist.ReduceOp.MAX)
                    times=vls[v.warmup:].cpu();b=x.nbytes*world
                    rows.append(dict(label=label,messages_per_peer_equivalent=n,distribution=load,
                        rank_sends=ns,rank_receives=nr,aggregate_collective_user_bytes=b,
                        latency_max_rank_us_p50=percentile(times[:,0],.5),latency_max_rank_us_p95=percentile(times[:,0],.95),
                        wall_us_samples=times[:,0].tolist(),device_event_us_samples=times[:,1].tolist() if gpu else None,
                        aggregate_application_GB_s=b/(percentile(times[:,0],.5)*1000)))
        save_json(v.output/f"rank{r}.json",dict(gate=file_sha(v.gate),backend=v.backend,world=world,width=v.width,
                 scope="Preallocated single return exchange, known splits, no dispatch, metadata discovery, codec or model; user-buffer bytes",results=rows))
    finally:dist.destroy_process_group()
if __name__=="__main__":main()
