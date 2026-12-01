"""Split development traces into rank-owned inputs and independent Phase 4 reference answers."""
from pathlib import Path
from types import MethodType
from unittest.mock import patch
import argparse
import json
import torch
from safetensors.torch import load_file,save_file
from shared import ARMS, ROOT, file_sha, save_json, weight_path
from dataclasses import replace
from live4 import State4
import live4
import prediction_api
from wire4 import encode4

def granite_trace(n,layers):
    from transformers import AutoTokenizer
    from granite_native import load
    from granite_fit import capture
    from granite_prepare import CACHE
    from environment4 import runner
    docs=json.loads((ROOT/"phase4/results/dev.json").read_text())["items"]
    # Re-tokenize single dev documents in their own contexts. Zero padding to right.
    tokenizer=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)
    docs=[dict(id=x["id"],cluster=x["cluster"],ids=tokenizer(x["text"],add_special_tokens=False)["input_ids"]) for x in docs]
    model=load();b=runner.Batch(model,docs,ROOT/"phase5")
    core=model.model
    x=core.embed_tokens(b.ids)*core.embedding_multiplier
    position=torch.arange(x.shape[1])
    kw=dict(attention_mask=core._update_causal_mask(None,x[:1],position,None,False),
            position_ids=position[None],use_cache=False,cache_position=position,
            position_embeddings=core.rotary_emb(x[:1],position[None]))
    for i,layer in enumerate(core.layers[:layers]):
        captured={}
        def wrap(block,h):
            out,logits,t=capture(block,h,b.mask.flatten())
            captured.update(t)
            return out,logits
        block=layer.block_sparse_moe
        with patch.object(block,"forward",MethodType(wrap,block)):
            x=layer(x,**kw)[0]
        yield {k:v[:n].contiguous() for k,v in captured.items()}

def olmoe_trace(n,layers):
    from prediction_capture import TRACE
    folder=TRACE/"dev/batch00";manifest=json.loads((folder/"manifest.json").read_text())
    for l in range(layers):
        p=folder/f"{l:02d}.safetensors";assert file_sha(p)==manifest["files"][p.name]
        t=load_file(str(p))
        assert len(t["rows"])>=n and len(t["rows"].unique())==len(t["rows"])
        yield {k:t[k][:n].contiguous() for k in ("h","experts","gates","raw")}

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--architecture",default="olmoe",choices=["olmoe","granite"])
    parser.add_argument("--world",type=int,default=2,choices=(2,4,8));parser.add_argument("--tokens",type=int,default=16)
    parser.add_argument("--layers",type=int,default=3);parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--source",choices=("auto","portable","checkpoint"),default="auto",
                        help="portable archives cover the documented small correctness cases")
    args=parser.parse_args()
    world,n,folder=args.world,args.tokens,args.out
    assert 1<=n<=576 and 1<=args.layers<=(16 if args.architecture=="olmoe" else 24)
    if folder.exists() and any(folder.iterdir()):raise ValueError("Use a new fixture folder")
    folder.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    granite=args.architecture=="granite";E=32 if granite else 64
    portable=Path(__file__).parent/"fixtures"/args.architecture
    meta=json.loads(portable.with_suffix(".json").read_text()) if portable.with_suffix(".json").is_file() else {}
    can_use=meta.get("tokens",0)>=n and meta.get("layers",0)>=args.layers
    if args.source=="portable" and not can_use:raise ValueError("Requested shape exceeds included development capture")
    if can_use and args.source!="checkpoint":
        p=portable.with_suffix(".safetensors");assert file_sha(p)==meta["capture_sha256"]
        assert file_sha(ROOT/"phase4/results/dev.json")==meta["split_sha256"]
        capture=load_file(str(p))
        traces=({k:capture[f"{l}/{k}"][:n] for k in ("h","experts","gates","raw")} for l in range(args.layers))
    else:
        traces=granite_trace(n,args.layers) if granite else olmoe_trace(n,args.layers)
    states={name:State4(replace(arm,ranks=world),torch.ones(1,n,dtype=torch.bool)) for name,arm in ARMS.items()}
    files={};weight_hashes={};loads=[]
    def save(path,data):
        path.parent.mkdir(parents=True,exist_ok=True);save_file({k:v.contiguous() for k,v in data.items()},str(path))
        files[str(path.relative_to(folder))]=file_sha(path)
    for l,t in enumerate(traces):
        x,e,g,raw=(t[k] for k in ("h","experts","gates","raw"));toks=torch.arange(n);dim=x.shape[-1]
        assert len(x)==n
        def weights(name,layer):
            return {"kind":"shared",**load_file(str(weight_path(args.architecture,layer)))}
        weight_hashes[str(l)]=file_sha(weight_path(args.architecture,l))
        for rank in range(world):
            owned=torch.where(toks%world==rank)[0]
            ix,j=torch.where(e.long()//(E//world)==rank)
            key=ix*E+e[ix,j].long()
            k=key.argsort()
            save(folder/f"rank{rank}"/f"{l:02d}.safetensors",dict(tokens=toks[owned],h=x[owned],
                 ids=e[owned],gates=g[owned],expert_key=key[k],expert_raw=raw[ix[k],j[k]]))
        for name,state in states.items():
            packets=[]
            def collect(y,a,rows,send,layer):
                w=encode4(y,a,rows,send,layer);packets.append(torch.from_numpy(w.copy()))
                return w
            with patch.object(live4,"encode4",collect),patch.object(prediction_api,"weights",weights):
                state.h=x
                state.record(g,e.long())
                y=state.combine(raw*g[:,:,None],e.long(),E)
            width=16+dim*2 if name=="grouped_bf16" else None
            if packets: wire=torch.cat(packets)
            else:
                from shared import packet_width
                wire=torch.empty((0,packet_width(state.arm,dim)),dtype=torch.uint8)
            save(folder/"oracle"/name/f"{l:02d}.safetensors",dict(combined=y,wire=wire))
        own=e.long()//(E//world)
        counts=[int(((own==i).any(1)&(toks%world!=i)).sum()) for i in range(world)]
        loads.append(counts)
    spec=dict(architecture=args.architecture,tokens=n,world=world,experts=E,width=dim,layers=args.layers,
              fixture="Phase 4 grouped BF16 development path; fixed routes and genuine per-expert returns",
              files=files,predictor_sha256=weight_hashes,global_remote_messages_per_sender=loads,
              source_split_sha256=file_sha(ROOT/"phase4/results/dev.json"),
              oracle_source_sha256={p:file_sha(ROOT/p) for p in ["phase4/live4.py","phase4/wire4.py","phase3/codec.py","phase3/offset.py"]})
    save_json(folder/"manifest.json",spec)
    print(args.architecture,world,n,args.layers,loads,flush=True)
if __name__=="__main__":main()
