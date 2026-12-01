"""Independently compare small public FP32 byte ranges with the cached BF16 weights."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
import requests
from safetensors import safe_open
import torch

BASE="https://huggingface.co/allenai/OLMoE-1B-7B-0125/resolve/9b0c1aa87e34a20052389dce1f0cf01da783f654"


def main(cache,out):
    index=json.loads((cache/"model.safetensors.index.json").read_text())["weight_map"]
    keys=["model.embed_tokens.weight","model.layers.2.self_attn.q_proj.weight","model.layers.5.mlp.gate.weight",
          "model.layers.8.mlp.experts.35.down_proj.weight","model.layers.11.mlp.experts.19.up_proj.weight",
          "model.layers.14.mlp.experts.63.gate_proj.weight","lm_head.weight"]
    rows=[]
    for key in keys:
        shard=index[key]
        def read(a,b):
            r=requests.get(f"{BASE}/{shard}?castcheck={a}-{b}",headers={"Range":f"bytes={a}-{b-1}"},timeout=60)
            r.raise_for_status();assert r.status_code==206 and len(r.content)==b-a
            assert r.headers["Content-Range"].startswith(f"bytes {a}-{b-1}/")
            return r.content
        start=8+struct.unpack("<Q",read(0,8))[0]
        info=json.loads(read(8,start))[key];assert info["dtype"]=="F32"
        off=info["data_offsets"][0];offset=int(np.prod(info["shape"]))//2
        a=start+off+offset*4
        vals=np.frombuffer(read(a,a+4096),dtype="<f4").copy()
        ref=torch.from_numpy(vals).bfloat16()
        with safe_open(cache/shard,framework="pt") as f:
            local=f.get_tensor(key).reshape(-1)[offset:offset+1024]
            assert torch.equal(local.view(torch.int16),ref.view(torch.int16))
        rows.append(dict(key=key,shard=shard,offset=offset,values=1024,identical=True))
    with out.open("x") as f:json.dump(rows,f,indent=2)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cache",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();main(a.cache,a.out)
