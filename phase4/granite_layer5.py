"""Two post-hoc diagnostic interventions only. No confirmation scoring or method selection."""
from dataclasses import replace
from unittest.mock import patch
import torch
from granite_native import load,forward
from granite_eval import adapter,metrics
from granite_fit import weights
from granite_diagnostic import OUT
from environment4 import read,locked,save,runner
from live4 import State4
from study4 import fitted
import prediction_api

@torch.inference_mode()
def main():
    docs=read(OUT/"plan.json")["docs"]
    assert len(docs)==12
    fixed={"mean_except_layer5":[l for l in range(24) if l!=5],"mean_only_layer5":[5]}
    locked(OUT/"layer5_plan.json",dict(roles=fixed,base="Stateless 2-bit fitted codec. Same weights and scales. Layer indices zero-based.",
                scope="post-hoc after a development routing jump and fit-only mean outlier. No candidate selection, no confirmation."))
    m=load();b=runner.Batch(m,docs,OUT);ref,tr=forward(m,b.ids)
    rt=torch.stack([v[0].byte() for v in tr]).reshape(24,*b.ids.shape,8)
    base=read(OUT/"plain.json")["items"];mean=read(OUT/"mean.json")["items"]
    for role,enabled in fixed.items():
        p=OUT/(role+".json")
        if p.exists():
            assert read(p)["input_sha256"]==b.tag
            continue
        original=prediction_api.endpoints;seen=[]
        def endpoint(name,layer,h,gates,ids,keys,ranks,nexperts):
            seen.append(layer)
            if layer in enabled:return original(name,layer,h,gates,ids,keys,ranks,nexperts)
            z=torch.zeros(len(keys),h.shape[-1]);return z,z
        st=State4(replace(fitted,prediction="mean"),b.mask)
        with patch.object(prediction_api,"weights",weights),patch.object(prediction_api,"endpoints",endpoint):
            y,ts=forward(m,b.ids,adapter(st))
        assert seen==list(range(24))
        items=metrics(b,ref,rt,y,ts,st)
        control=mean if role=="mean_except_layer5" else base
        assert all(r["layer_changed"][:6]==s["layer_changed"][:6] for r,s in zip(items,control))
        save(p,dict(input_sha256=b.tag,mean_enabled_layers=enabled,items=items))
        print(role,flush=True)
if __name__=="__main__":main()
