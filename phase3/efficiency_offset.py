"""Additional timing of the development-promoted slope/intercept ordinary codecs."""
import argparse
import hashlib
import json
from pathlib import Path
import torch

from codec import Arm
from efficiency import HERE,benchmark_codec,messages
from stages import trace_finalists,v1plain


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--trace",type=Path,default=HERE/"temporal_results/trace.pt")
    p.add_argument("--out",type=Path,default=HERE/"efficiency_results/offset.json")
    args=p.parse_args()
    if args.out.exists():raise FileExistsError(args.out)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x,keys=messages(torch.load(args.trace,weights_only=True))
    arms=[v1plain,Arm(bits=2,group=32,rot=0,codec="offset"),
          trace_finalists(3)[0],Arm(bits=3,group=64,rot=128,codec="offset")]
    rows=[benchmark_codec(a,x,keys,31) for a in arms]
    out=dict(layer=6,messages=len(x),width=x.shape[1],threads=1,repetitions=31,
             trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
             source_sha256={p:hashlib.sha256((HERE/p).read_bytes()).hexdigest() for p in ["codec.py","offset.py","efficiency.py","efficiency_offset.py"]},
             records=rows)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":main()
