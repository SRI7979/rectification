"""Archive a small rank-count-independent development capture from a verified sharded fixture."""
from pathlib import Path
import argparse
import torch
from safetensors.torch import load_file,save_file
from shared import read,save_json,file_sha

def main():
    a=argparse.ArgumentParser();a.add_argument("--fixture",type=Path,required=True);a.add_argument("--out",type=Path,required=True)
    v=a.parse_args();m=read(v.fixture/"manifest.json");data={};world=m["world"];d=m["width"];E=m["experts"];n=m["tokens"]
    for l in range(m["layers"]):
        rank=[]
        for i in range(world):
            p=f"rank{i}/{l:02d}.safetensors";assert file_sha(v.fixture/p)==m["files"][p];rank.append(load_file(str(v.fixture/p)))
        h=torch.empty(n,d,dtype=torch.bfloat16);e=torch.empty(n,8,dtype=torch.uint8);g=torch.empty(n,8,dtype=torch.bfloat16)
        raw=torch.empty(n,8,d,dtype=torch.bfloat16)
        for r in rank:
            t=r["tokens"];h[t]=r["h"];e[t]=r["ids"];g[t]=r["gates"]
        globalkey=torch.arange(n)[:,None]*E+e.long()
        for i,r in enumerate(rank):
            t,j=torch.where(e.long()//(E//world)==i)
            if len(t):
                k=globalkey[t,j];ix=torch.searchsorted(r["expert_key"],k)
                assert torch.equal(r["expert_key"][ix],k);raw[t,j]=r["expert_raw"][ix]
        for k,val in dict(h=h,experts=e,gates=g,raw=raw).items():data[f"{l}/{k}"]=val
    v.out.mkdir(exist_ok=True,parents=True);arch=m["architecture"];target=v.out/f"{arch}.safetensors"
    save_file(data,str(target));save_json(v.out/f"{arch}.json",dict(architecture=arch,tokens=n,layers=m["layers"],
        capture_sha256=file_sha(target),reference_fixture_sha256=file_sha(v.fixture/"manifest.json"),
        split_sha256=m["source_split_sha256"],scope=m["fixture"]))
if __name__=="__main__":main()
