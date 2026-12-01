"""Identify the byte field, group and operands for the inherited strict layer failures."""
from pathlib import Path
import json
import sys
from unittest.mock import patch

import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'phase6/nvidia'))
import device_codec as dc
import rate_bench as rate
import recurrent_gate as recurrent
import fit_boundary as ordered
import fit_boundary_probe as stages
import codec


@torch.inference_mode()
def examine(arch,name):
    width={"olmoe":2048,"granite":1024}[arch]
    fs,info=recurrent.frames(arch,[2,3],None,torch.device("cpu"))
    n=len(fs[0]["token"])
    key=rate.ARMS[name]
    spec=dc.MODES[key]
    with patch.object(dc,"source",ordered.source):
        hardware=dc.Host6(key,width,8,torch.device("cpu"))
    oracle=rate.dist.CpuCodec(name,width,8)
    st=hardware.state(n)
    rf=oracle.state(n)
    problems=[]
    for f in fs:
        pred=rate.predict(f,True) if spec.predictive else None
        hist=rf.get(0,f["slots"].long()) if spec.history else 0
        u=f["y"].float()-(pred if pred is not None else 0)+.75*hist
        gold=rate.send(oracle,f,pred,rf)
        out=rate.send(hardware,f,pred,st)
        bad=torch.nonzero(gold!=out)
        if not len(bad):continue
        actual=stages.stage(u,spec,"dense","dense")
        model=stages.stage(u,spec,"dense","ordered")
        def codebytes(w):
            return torch.from_numpy(codec.unpacked(w[:,16:16+width*spec.bits//8].numpy(),spec.bits))
        codes,golden=codebytes(out),codebytes(gold)
        for m,j in bad.tolist():
            if j<16:field="header";group=-1
            elif j<16+width*spec.bits//8:field="payload";group=(j-16)*8//(spec.bits*spec.group)
            else:
                loc=(j-16-width*spec.bits//8)//2
                field="slope" if loc<width//spec.group else "offset"
                group=loc%(width//spec.group)
            obs=dict(row=m,byte=j,field=field,group=group,actual=int(out[m,j]),expected=int(gold[m,j]),
                     layer=f["layer"],token=int(f["token"][m]),sender=int(f["sender"][m]))
            if group>=0:
                sl=slice(group*spec.group,(group+1)*spec.group)
                obs["wrong_code_indices"]=torch.nonzero(codes[m,sl]!=golden[m,sl]).flatten().tolist()
                obs["dense_vs_emulated_order"]={k:int((actual[k][m,group]!=model[k][m,group]).sum()) for k in ("initial","s16","b16","code")}
                obs["fit_oracle"]={k:float(actual[k][m,group,0]) for k in ("s","s16","b","b16")}
                start=16+width*spec.bits//8
                obs["installed_params"]={tag:buf[m,start:].contiguous().view(torch.float16).view(2,-1)[:,group].float().tolist() for tag,buf in (("device_source",out),("reference",gold))}
            problems.append(obs)
    return dict(architecture=arch,arm=name,panel=info,differences=problems)


if __name__=="__main__":
    rate.register()
    torch.set_num_threads(1)
    result=[examine("olmoe","shared32_p3_stateless"),examine("granite","shared32_fit4_single")]
    target=HERE/"diagnosis.json"
    obj=dict(source=dc.sha(__file__),ordered=ordered.digest(),results=result)
    text=json.dumps(obj,indent=2)+"\n"
    if target.exists() and target.read_text()!=text:raise ValueError("Different previous result")
    target.write_text(text)
    print(json.dumps(result,indent=2))
