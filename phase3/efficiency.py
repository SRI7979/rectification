"""Development-only single-thread encoder, decoder and state microbenchmarks."""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import gc
import hashlib
import json
import math
import platform
import statistics
import sys
import tempfile
from time import perf_counter_ns
import tracemalloc

import numpy as np
import torch
from common import HERE, Store
from codec import Arm, decode, decode_codes, packet, parameters, parts
from stages import grouped, trace_finalists, v1plain

def messages(trace,layer=6):
    values = trace["values"][layer]
    tok = trace["tokens"]
    sender = trace["ids"][layer].long() // 8
    active,inv = (tok[:,None]*8+sender).flatten().unique(sorted=True,return_inverse=True)
    y = torch.zeros(len(active),values.shape[-1]).index_add_(0,inv,values.flatten(0,1).float()).bfloat16().float()
    remote = active%8 != (active//8)%8
    return y[remote],active[remote]


def peak(fn):
    """Independent peaks from Kineto allocator events and Python/NumPy tracing."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as profile:
        result = fn()
        del result
    with tempfile.TemporaryDirectory() as directory:
        f = Path(directory)/"cpu.json"
        profile.export_chrome_trace(str(f))
        events = json.loads(f.read_text())["traceEvents"]
    events = sorted((e for e in events if e.get("name")=="[memory]"),key=lambda e:e["ts"])
    total = largest = 0
    for e in events:
        total += e["args"]["Bytes"]
        largest = max(largest,total)
    gc.collect()
    tracemalloc.start()
    result = fn()
    _,python_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del result
    return dict(torch_incremental_peak=largest,python_numpy_incremental_peak=python_peak)


def bench(functions,reps):
    samples = {k:[] for k in functions}
    keys = list(functions)
    for i in range(reps+4):
        # Rotate order so the same stage does not always run on the preceding stage's cache.
        for key in keys[i%len(keys):]+keys[:i%len(keys)]:
            tick = perf_counter_ns()
            result = functions[key]()
            elapsed = perf_counter_ns()-tick
            del result
            if i>=4:
                samples[key].append(elapsed/1e6)
    return {k:dict(milliseconds=v,median_ms=statistics.median(v),q25_ms=float(np.quantile(v,.25)),
                   q75_ms=float(np.quantile(v,.75)),**peak(functions[k])) for k,v in samples.items()}


def benchmark_codec(a,x,k,reps,layer=6):
    n,h = x.shape
    rows, send = k//8,k%8
    wire = packet(x,a,rows,send,layer)
    assert wire.nbytes == n*sum(parts(a))
    funcs = {"encode_header_codes_params":lambda:packet(x,a,rows,send,layer),
             "receiver_unpack_decode":lambda:decode(wire,a,h)}
    if a.bits:
        idx,meta = parameters(x,a,layer)
        # A sender can retain its own chosen codes and encoded metadata to reconstruct.
        assert torch.equal(decode_codes(idx,meta,a),decode(wire,a,h))
        funcs["sender_decode_from_codes"] = lambda:decode_codes(idx,meta,a)
    rot = abs(a.rot)
    per_transform = h*(2*rot-1) if rot else 0
    return dict(arm=asdict(a),bytes_per_packet=dict(zip(["codes","params","header"],parts(a))),
                observed_wire_bytes=wire.nbytes,bench=bench(funcs,reps),
                setup_bytes_per_replica=dict(dense_matrix_fp32=rot*rot*4,
                    signed_mask_fp32=4*h if a.rot>0 else 0,
                    codebook_fp32=(1<<a.bits)*4 if a.codec in ("lloyd","asym") else 0,
                    shaping_direction_fp32=4*h if a.spatial else 0),
                operations_per_transform=dict(dense_scalar_mul_add=per_transform,
                    hypothetical_fwht_add_sub=h*int(math.log2(rot)) if rot else 0,
                    hypothetical_fwht_normalize_mul=h if rot else 0,
                    sign_changes=h if a.rot>0 else 0))


def benchmark_state(kind,method,x,q,keys,reps):
    n,h=x.shape
    nt = int((keys//8).max())+1
    stores=[Store(kind,nt,8,h) for _ in range(2 if method=="echo" else 1)]
    for s in stores:
        s.put(keys,(x-q)*.5)
    def step():
        hist=[s.get(keys) for s in stores]
        corr=.35*hist[0]+.65*hist[1] if method=="echo" else hist[0]
        u=x+.75*corr
        # Fixed decoded packet in this isolated timing allows removal of all encoding cost.
        r=u-q
        if method=="echo":
            for i,(s,beta) in enumerate(zip(stores,[.7,.3])):
                s.put(keys,beta*hist[i]+(1-beta)*r)
        else:
            stores[0].put(keys,r)
        return u
    cost = {"fp32":4*h,"bf16":2*h,"q8":h+2*h//64}[kind]
    return dict(storage=kind,method=method,sample_padded_tokens=nt,
                allocated_state_bytes=sum(s.nbytes for s in stores),
                allocated_for_2048_tokens=(2048*(8 if kind=="fp32" else 7)*cost*len(stores)),
                logical_state_rw_bytes_per_remote_send=2*len(stores)*cost,bench=bench({"state_step":step},reps))


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--trace",type=Path,default=HERE/"temporal_results/trace.pt")
    ap.add_argument("--out",type=Path,default=HERE/"efficiency_results/measurements.json")
    ap.add_argument("--reps",type=int,default=21)
    args=ap.parse_args()
    if args.out.exists():
        raise FileExistsError("choose a fresh path")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x,keys=messages(torch.load(args.trace,weights_only=True))
    arms=[grouped,v1plain,replace(v1plain,rot=32)]
    for b in (2,3):
        arms.extend(trace_finalists(b))
    arms.append(replace(trace_finalists(2)[0],spatial=True))
    codec=[benchmark_codec(a,x,keys,args.reps) for a in arms]
    q=decode(packet(x,v1plain,keys//8,keys%8,6),v1plain,x.shape[1])
    state=[benchmark_state(kind,method,x,q,keys,args.reps) for method in ("rect","echo") for kind in ("fp32","bf16","q8")]
    gc.collect()
    tracemalloc.start()
    numpy_test=np.empty(65536,np.uint8)
    detected=tracemalloc.get_traced_memory()[1]>=numpy_test.nbytes
    tracemalloc.stop()
    assert detected
    out=dict(messages=len(x),layer=6,width=x.shape[1],threads=1,platform=platform.platform(),python=sys.version,
             torch=torch.__version__,numpy=np.__version__,trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
             repetitions=args.reps,trace_detects_numpy=detected,
             source_sha256={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in ["codec.py","spatial.py","efficiency.py"]},
             codecs=codec,state=state)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
