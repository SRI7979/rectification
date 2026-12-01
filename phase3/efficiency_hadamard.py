"""Wall time and numerical equivalence of dense versus eager butterfly transforms on dev messages."""
import argparse
from pathlib import Path
from unittest.mock import patch
import json
import math

import torch
import codec
from efficiency import HERE, messages, bench
from stages import trace_finalists


def fwht(x,rot,inv=False):
    if not rot:
        return x
    n=abs(rot)
    y=x*codec.signs(x.shape[-1]) if rot>0 and not inv else x
    original=y.shape
    for level in range(n.bit_length()-1):
        k=1<<level
        pairs=y.reshape(-1,2,k)
        a,b=pairs[:,0],pairs[:,1]
        y=torch.cat([a+b,a-b],dim=-1)
    y=y.reshape(original)*(1/math.sqrt(n))
    return y*codec.signs(x.shape[-1]) if rot>0 and inv else y


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=HERE/"efficiency_results/hadamard.json")
    parser.add_argument("--trace",type=Path,default=HERE/"temporal_results/trace.pt")
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    torch.set_num_threads(1)
    x,keys=messages(torch.load(args.trace,weights_only=True))
    entries=[]
    for b in (2,3):
        a=trace_finalists(b)[0]
        n=abs(a.rot)
        ref=codec.rotate(x,a.rot)
        fw=fwht(x,a.rot)
        roundtrip=fwht(fw,a.rot,inv=True)
        codes,meta=codec.parameters(x,a,6)
        with patch.object(codec,"rotate",fwht):
            codes_fw,meta_fw=codec.parameters(x,a,6)
        times=bench({"dense":lambda:codec.rotate(x,a.rot),"butterfly":lambda:fwht(x,a.rot)},31)
        entries.append(dict(bits=b,rotation=a.rot,
                            normalized_max_abs=(ref-fw).abs().max().item()/x.abs().max().item(),
                            roundtrip_relative_rms=(roundtrip-x).norm().item()/x.norm().item(),
                            changed_codes=int((codes_fw!=codes).sum()),total_codes=codes.numel(),
                            changed_parameter_bytes=int((meta_fw!=meta).sum()),total_parameter_bytes=int(meta.size),
                            widths=n,bench=times))
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(dict(sample="110 actual dev vectors, layer 6",
                        messages=len(x),data_width=x.shape[-1],threads=1,repetitions=31,arms=entries),indent=2)+"\n")

if __name__=="__main__":main()
