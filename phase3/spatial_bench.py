"""CPU sender-quantizer timing on captured real development messages, no model load."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter_ns
import torch

from spatial import shape_codes
from spatial_oracle import packet_levels
from method import encode

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, default=HERE/"temporal_results/trace.pt")
    ap.add_argument("--directions", type=Path, default=HERE/"spatial_results/directions.pt")
    ap.add_argument("--out", type=Path, default=HERE/"spatial_results/timing.json")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    trace = torch.load(args.trace,weights_only=True)
    layer = 6
    all_values = trace["values"][layer].float()
    senders = trace["ids"][layer].long() // 8
    keys = trace["tokens"][:,None]*8 + senders
    active,inv = keys.flatten().unique(sorted=True,return_inverse=True)
    x = torch.zeros(len(active),all_values.shape[-1]).index_add_(0,inv,all_values.flatten(0,1))
    x = x[active%8 != (active//8)%8].bfloat16().float()
    direction = torch.load(args.directions,weights_only=True)[str(layer)]["static"]
    samples = {k: [] for k in ["nearest","one_flip"]}
    out = None
    # Interleave conditions and reverse order every other round to reduce time drift.
    for iteration in range(35):
        for mode in (["nearest","one_flip"] if iteration%2==0 else ["one_flip","nearest"]):
            start = perf_counter_ns()
            if mode == "nearest":
                out = encode(x,2,32,"affine",2)
            else:
                q,a = packet_levels(x)
                mask = shape_codes(x,q,a,direction)
                out = torch.where(mask,a,q)
            duration = (perf_counter_ns()-start)/1e6
            if iteration>=4:
                samples[mode].append(duration)
    assert torch.isfinite(out).all()
    args.out.parent.mkdir(exist_ok=True,parents=True)
    med = {k:statistics.median(v) for k,v in samples.items()}
    args.out.write_text(json.dumps(dict(messages=len(x),width=x.shape[-1],layer=layer,threads=1,
        repetitions=31,unit="milliseconds per entire matrix, encoding and reconstructing, no serialization",
        trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),samples=samples,median=med,
        median_ratio=med["one_flip"]/med["nearest"]),indent=2)+"\n")

if __name__ == "__main__":
    main()
