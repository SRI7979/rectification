"""Stream real expert dispatches and unweighted BF16 expert outputs on fit and development documents."""
import argparse
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from types import MethodType
import torch
from safetensors.torch import save_file

sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"phase3"))
from common import CACHE,seed_model,filehash
from communication import route
from runner import save

TRACE=Path(os.environ.get("RECT_PRED_TRACE",Path.home()/"Library/Caches/rectification-phase4/pairs"))
RESULT=HERE/"prediction_results"
H=2048

@torch.inference_mode()
def capture(model,items,layer_root):
    width=(max(len(x["ids"]) for x in items)+7)//8*8
    ids=torch.zeros(len(items),width,dtype=torch.long)
    mask=torch.zeros_like(ids,dtype=torch.bool)
    for n,item in enumerate(items):
        ids[n,:len(item["ids"])]=torch.tensor(item["ids"]);mask[n,:len(item["ids"])]=True
    rows=torch.where(mask.flatten())[0]
    patched=[]
    def traced(layer,block,x):
        hidden=x.flatten(0,1)
        logits=block.gate(hidden)
        gates,expert=route(block,logits,x.dtype)
        raw=torch.empty(len(hidden),expert.shape[1],x.shape[-1],dtype=x.dtype)
        for e,expert_module in enumerate(block.experts):
            slot,token=torch.where(expert.T==e)
            if len(slot):raw[token,slot]=expert_module(hidden[token])
        weighted=raw*gates[:,:,None]
        key=torch.arange(len(hidden))[:,None]*8+expert//8
        active,inv=key.flatten().unique(sorted=True,return_inverse=True)
        groups=torch.zeros(len(active),H).index_add_(0,inv,weighted.flatten(0,1).float()).bfloat16()
        combined=torch.zeros(len(hidden),H).index_add_(0,active//8,groups.float()).bfloat16()
        path=layer_root/f"{layer:02d}.safetensors";tmp=path.with_suffix(".tmp")
        save_file(dict(h=hidden[rows].contiguous(),raw=raw[rows].contiguous(),experts=expert[rows].byte(),
                       gates=gates[rows],rows=rows.to(torch.int32),document=(rows//width).short()),str(tmp))
        tmp.replace(path)
        return combined.reshape_as(x),logits
    try:
        for layer,decoder in enumerate(model.model.layers):
            b=decoder.mlp;patched.append((b,b.forward))
            b.forward=MethodType(lambda block,x,j=layer:traced(j,block,x),b)
        model.model(ids,use_cache=False)
    finally:
        for b,f in patched:b.forward=f

def main():
    p=argparse.ArgumentParser();p.add_argument("--batch",type=int,default=12)
    p.add_argument("--source",type=Path,default=HERE/"results")
    opt=p.parse_args();model=seed_model(CACHE)
    source={};stats={}
    for split,maxrows in (("fit",3072),("dev",768)):
        src=opt.source/(split+".json");data=json.loads(src.read_text())["items"]
        # Preserve every document, capping prefix length when the manifest is large.
        cap=min(max(map(lambda x:len(x["ids"]),data)),maxrows//len(data))
        items=[dict(r,ids=r["ids"][:cap]) for r in data]
        source[split]=set(i["cluster"] for i in items)
        if split=="dev":assert source["fit"].isdisjoint(source["dev"])
        batches=[]
        for start in range(0,len(items),opt.batch):
            sub=items[start:start+opt.batch];folder=TRACE/split/f"batch{start//opt.batch:02d}"
            folder.mkdir(parents=True,exist_ok=True);done=folder/"manifest.json"
            spec=dict(source_sha256=filehash(src),revision="9b0c1aa87e34a20052389dce1f0cf01da783f654",
                      cap=cap,items=sub,source_script=filehash(Path(__file__)),ranks=8)
            if done.exists():
                b=json.loads(done.read_text())
                if b["spec"]!=spec:raise ValueError(f"Stale capture {folder}")
            else:
                begin=perf_counter();capture(model,sub,folder)
                b=dict(spec=spec,seconds=perf_counter()-begin,files={p.name:filehash(p) for p in sorted(folder.glob("*.safetensors"))})
                save(done,b)
            batches.append(b);print(split,start,len(sub),b["seconds"],flush=True)
        stats[split]=batches
    save(RESULT/"capture.json",stats)
if __name__=="__main__":main()
