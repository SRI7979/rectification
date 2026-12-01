"""Replay every promoted layer fit and test target-token isolation with destroyed neighbors."""
import json
from pathlib import Path
import torch
from prediction_capture import HERE,RESULT,filehash,save
from prediction_fit import load,params,shared,paths
from prediction_api import endpoints,weights

@torch.inference_mode()
def main():
    scope=list(range(16));torch.set_num_threads(2)
    overview={}
    for layer in scope:
        train=load("fit",layer);f=params(train)
        ref={"mean":{"b":f[5].bfloat16()},"shared32":shared(train,f,32,False,layer)}
        d=load("dev",layer)
        n=8;d={k:v[:n] for k,v in d.items()}
        h=d["h"];e=d["experts"].long();g=d["gates"];row,send,_=paths(d)
        key=(row*8+send)[row==3]
        mask=torch.arange(len(h))!=3
        bad_x=h.clone();bad_x[mask]=torch.nan
        bad_g=g.clone();bad_g[mask]=torch.nan
        bad_e=e.clone();bad_e[mask]=255
        count=torch.bincount(train["experts"].flatten().long(),minlength=64)
        checks={"fit_routed_counts":count.tolist(),"tested_token":3,"methods":{}}
        for name,actual in ref.items():
            model=weights(name,layer)
            eq={k:torch.equal(v,actual[k]) for k,v in model.items() if k!="kind"}
            p=endpoints(name,layer,h,g,e,key,8,64)
            isolated=endpoints(name,layer,bad_x,bad_g,bad_e,key,8,64)
            unchanged=[torch.equal(a,b) for a,b in zip(p,isolated)]
            assert all(eq.values()) and all(unchanged)
            checks["methods"][name]=dict(refit=eq,untouched_target_send_home=unchanged,
                   model_sha256=filehash(RESULT/"models"/name/f"{layer:02d}.safetensors"))
        overview[layer]=checks
    save(RESULT/"replay.json",dict(layers=overview,threads=2,
             source={p.name:filehash(p) for p in (HERE/"prediction.py",HERE/"prediction_capture.py",HERE/"prediction_fit.py",HERE/"prediction_api.py",Path(__file__))},
             fit_manifest_sha256=filehash(HERE/"results/fit.json")))
    print("All 16 layers, both promoted predictor families: every fitted BF16 tensor exact; neighbors independent.")
if __name__=="__main__":main()
