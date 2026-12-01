"""Fixed M4-oracle arithmetic as CUDA C++ and host translation. No historical sources are written."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from safetensors.torch import load_file

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"phase6/nvidia"))

import device_codec as dc
import fit_boundary as ordered
import rate_bench as rate
import recurrent_gate as recurrent
from adapter import register,shared
from study4 import fitted,cr

HISTORICAL=list(rate.ARMS)
PHASE7=[]
for bits,rot in ((3,128),(4,0)):
    for tag,pred,fb in (("ordinary",False,False),("cr",False,True),("pred",True,False),("pred_cr",True,True)):
        name=f"p7_{tag}{bits}"
        PHASE7.append(name)
        dc.MODES[name]=dc.Mode(bits,64,rot,int(fb),pred)
        rate.ARMS[name]=name

def setup():
    register()
    for name in PHASE7:
        spec=dc.MODES[name]
        arm=replace(fitted,bits=spec.bits,group=64,rot=spec.rotation)
        if spec.history:arm=cr(arm)
        if spec.predictive:arm=replace(arm,prediction="shared32")
        shared.ARMS[name]=arm


def source(mode):
    original=ordered.source(mode)
    start=original.index("DEVICE float ordered_fit_sum(")
    end=original.index("template<int op> DEVICE float reduce_fit",start)
    return original[:start]+(HERE/"reduce4.cuh").read_text()+"\n"+original[end:]


def sources():
    return (dc.build_id()|ordered.digest()|
            {str(p.relative_to(ROOT)):dc.sha(p) for p in (Path(__file__),HERE/"reduce4.cuh",HERE/"TESTS.md",
              dc.HERE/"recurrent_gate.py",ROOT/"phase3/offset.py",ROOT/"phase3/codec.py")})


def probe():
    torch.manual_seed(71053);torch.set_num_threads(1)
    report={}
    for group in (32,64):
        x=torch.randn((16,32,group));gold=x.sum(-1)
        cells={}
        for width in (4,8):
            a=x.reshape(-1,group//width,width);p=torch.zeros((len(a),4,width))
            for i in range(a.shape[1]):p[:,i%4]+=a[:,i]
            v=((p[:,0]+p[:,1])+p[:,2])+p[:,3];total=v[:,0].clone()
            for i in range(1,width):total+=v[:,i]
            result=total.reshape_as(gold)
            cells[str(width)]=int((gold!=result).sum())
        report[str(group)]=dict(rows=gold.numel(),different_by_vector_width=cells)
    return report


def late_panel(arch,dev):
    width,nexperts={"granite":(1024,32),"olmoe":(2048,64)}[arch]
    base=Path.home()/"Library/Caches"
    folder=base/("rectification-phase4/pairs/dev/batch00" if arch=="olmoe" else "rectification-phase5/algorithm-traces/granite/dev")
    layers=[12,13] if arch=="olmoe" else [20,21]
    docrow=None;frames=[];w=rate.WORLD
    manifest={}
    for l in layers:
        path=folder/f"{l:02d}.safetensors";manifest[path.name]=dc.sha(path)
        d=load_file(str(path))
        idx=d["rows"][32:48]
        assert len(idx)==16
        if docrow is None:docrow=idx
        else:assert torch.equal(docrow,idx)
        # 16 locally indexed measured positions; contiguous eight-way virtual placement.
        q={f"{l}/{k}":d[k][32:48].contiguous() for k in ("h","raw","experts","gates")}
        frames.append(rate.frame(q,l,nexperts))
    a,b=frames
    keys=a["active"]
    keys=keys[(keys%w!=keys//w%w)&torch.isin(keys,b["active"])]
    assert len(keys)>=1
    fs=[rate.materialize(fr,keys,len(keys),16,arch,l,dev) for l,fr in zip(layers,frames)]
    return fs,dict(layers=layers,tested_pairs=len(keys),capture=manifest,rows=docrow.tolist(),
                   weights=[dc.sha(shared.weight_path(arch,l)) for l in layers])


@torch.inference_mode()
def screen(args):
    dev=torch.device(args.device)
    if dev.type=="cuda":
        if not args.device_gate:raise ValueError("Physical execution requires its Phase 6 device gate.")
        torch.cuda.set_device(dev);torch.backends.cuda.matmul.allow_tf32=False
        ordered.check_device_gate(args.device_gate,dev)
    elif dev.type!="cpu":raise ValueError("Select cpu or physical cuda:N")
    known=probe()
    if dev.type=="cpu" and any(z["different_by_vector_width"]["4"] for z in known.values()):
        raise ValueError("This CPU scalar oracle has different sum arithmetic; use the pinned Apple reference environment.")
    arms=HISTORICAL+PHASE7 if not args.arm else args.arm
    unknown=set(arms)-set(HISTORICAL+PHASE7)
    if unknown:raise ValueError(f"Unknown candidates {unknown}")
    results={}
    for arch in ("olmoe","granite"):
        width=2048 if arch=="olmoe" else 1024
        panel=[]
        for index,(layers,limit) in enumerate([([0,1],2),([0,1],None),([2,3],None),(None,None)]):
            frames,meta=late_panel(arch,dev) if layers is None else recurrent.frames(arch,layers,limit,dev)
            with patch.object(dc,"source",source):checks=rate.screen(frames,arms,width,dev)
            for rows in checks.values():
                for row in rows:
                    if "layer" in row:row["layer"]=meta["layers"][row["layer"]]
            panel.append(dict(fixture=meta,arms=checks))
            print(arch,index,meta["tested_pairs"],flush=True)
        passed=[k for k in arms if all(r["strict_layer_pass"] and r["bytes_different"]==0
                                       for observation in panel for r in observation["arms"][k])]
        results[arch]=dict(panels=panel,eligible=passed,rejected=[k for k in arms if k not in passed])
    return dict(backend=str(dev),scope="Host-translated CUDA source" if dev.type=="cpu" else "Single physical CUDA device, fixed-operand two-layer codec checks",
                source=sources(),sum_probe=known,results=results,torch=str(torch.__version__),
                device_gate_sha256=dc.sha(args.device_gate) if dev.type=="cuda" else None,
                physical_device_name=torch.cuda.get_device_name(dev) if dev.type=="cuda" else None,
                physical_uuid=str(torch.cuda.get_device_properties(dev).uuid) if dev.type=="cuda" else None)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("mode",choices=("probe","offline","screen"))
    parser.add_argument("--output",type=Path,required=True);parser.add_argument("--device",default="cpu")
    parser.add_argument("--arm",nargs="+");parser.add_argument("--device-gate",type=Path)
    a=parser.parse_args()
    if a.output.exists():raise ValueError("Choose a new output file")
    setup();torch.set_num_threads(1)
    if a.mode=="offline":
        import compile_offline
        compile_offline.MODES={k:dc.MODES[rate.ARMS[k]] for k in HISTORICAL+PHASE7}
        compile_offline.source=source;compile_offline.build_id=sources
        sys.argv=[sys.argv[0],"--output",str(a.output)]
        compile_offline.main()
    else:
        result=screen(a) if a.mode=="screen" else dict(results=probe(),source=sources(),torch=str(torch.__version__))
        a.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
