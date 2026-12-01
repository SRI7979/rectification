"""Build a portable correctness fixture from OLMoE development dispatches."""
import os
from pathlib import Path
import sys
import json
import hashlib

import torch
from safetensors.torch import load_file,save_file
from cuda_codec import HERE
sys.path.insert(0,str(HERE.parent/"phase4"))
from prediction_capture import TRACE,RESULT
from prediction import grouped,weights_from_file
from environment4 import filehash

OUT=HERE/"cuda_results"/"captured.safetensors"
LAYERS=(0,3,8)

def build():
    torch.set_num_threads(1)
    files={}
    root=TRACE/"dev"/"batch00"
    expected=json.loads((root/"manifest.json").read_text())["files"]
    groups=[];captures=[];indices=[]
    for layer in LAYERS:
        f=f"{layer:02d}.safetensors";path=root/f
        assert filehash(path)==expected[f]
        files["trace_"+f]=expected[f]
        d=load_file(str(path));d={k:v[:16] for k,v in d.items()}
        e=d["experts"].long()
        keys=(d["rows"].long()[:,None]*8+e//8)
        active,inv=keys.flatten().unique(sorted=True,return_inverse=True)
        values=(d["raw"]*d["gates"][:,:,None]).flatten(0,1).float()
        y=torch.zeros(len(active),values.shape[-1]).index_add_(0,inv,values).bfloat16()
        groups.append(y);indices.append(active);captures.append(d)
    common=sorted(set.intersection(*(set(i.tolist()) for i in indices)))
    common=[k for k in common if k%8!=k//8%8]
    # Include a row with two distinct senders to exercise ordered accumulation.
    first=next(k//8 for k in common if sum(q//8==k//8 for q in common)>=2)
    keys=[k for k in common if k//8==first][:2]+[next(k for k in common if k//8!=first)]
    key=torch.tensor(keys);rows=key//8;senders=key%8
    data={"tokens":rows.int(),"senders":senders.int(),"layers":torch.tensor(LAYERS),"keys":key}
    for layer,active,y,d in zip(LAYERS,indices,groups,captures):
        data[f"y_{layer}"]=y[torch.searchsorted(active,key)]
        path=RESULT/"models"/"shared32"/f"{layer:02d}.safetensors"
        files["weight_"+path.name]=filehash(path)
        w=weights_from_file(path,"shared32")
        local_rows=torch.searchsorted(d["rows"].long(),rows)
        p=grouped(d["h"],d["experts"].long(),d["gates"],w,local_rows,senders)
        data[f"p_{layer}"]=p
    OUT.parent.mkdir(parents=True,exist_ok=True)
    # Avoid nondeterministic archive headers on rebuild; compare tensors if it exists.
    if OUT.exists():
        old=load_file(str(OUT));assert old.keys()==data.keys() and all(torch.equal(old[k],v) for k,v in data.items())
    else:save_file(data,str(OUT))
    (OUT.parent/"fixture.json").write_text(json.dumps(dict(source="Phase 4 OLMoE development capture, batch00; first 16 physical positions, three token/sender pairs present at all three layers",
        fixture_sha256=filehash(OUT),source_hashes=files,layers=LAYERS,keys=keys),indent=2)+"\n")

if __name__=="__main__":build()
