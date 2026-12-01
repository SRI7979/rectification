"""Exploratory reporting for the separate Granite development diagnostic."""
from pathlib import Path
import math
import numpy as np
from environment4 import read,save,HERE4
from granite_diagnostic import OUT,ROLES

def report():
    plan=read(OUT/"plan.json");docs=plan["docs"]
    rng=np.random.default_rng(41034);draw=rng.integers(len(docs),size=(16000,len(docs)))
    tokens=np.array([len(x["ids"])-1 for x in docs]);n=sum(tokens)
    results={};loss={}
    for role in ROLES:
        d=read(OUT/(role+".json"));r=d["items"];layers=d["layers"]
        assert [(a["id"],a["tokens"]) for a in r]==[(a["id"],len(a["ids"])-1) for a in docs]
        loss[role]=np.array([v["nll_sum"] for v in r]);L=loss[role].sum()/n
        result=dict(nll=L,ppl=math.exp(L),acc=sum(x["correct"] for x in r)/n,
                    routes=sum(x["changed"] for x in r)/sum(x["route_total"] for x in r))
        results[role]=result
        if role=="native":continue
        live=np.array([[v["totals"][k] for k in ("source_sse","direct_sse","eligible_sse","prediction_sse")] for v in layers])
        q=np.array([v["magnitude_quartiles"] for v in layers]).sum(0)
        result.update(direct_to_source=live[:,1].sum()/live[:,0].sum(),median_per_layer_direct_ratio=float(np.median(live[:,1]/live[:,0])),
                      scales=[min(v["min_scale"] for v in layers),max(v["max_scale"] for v in layers)],
                      zero_scales=sum(v["zero_scale"] for v in layers),zero_nonconstant=sum(v["zero_scale_nonconstant"] for v in layers),
                      nscales=sum(v["groups"] for v in layers),
                      endpoint_max=max(v["endpoint_max_error"] for v in layers),independent_decoder_max=max(v["decoder_max_error"] for v in layers),
                      mean_formula_max=max(v["mean_formula_max_error"] for v in layers),
                      direct_error_by_layer=live[:,1].tolist(),source_energy_by_layer=live[:,0].tolist(),
                      direct_ratio_by_layer=(live[:,1]/live[:,0]).tolist(),
                      top_direct_errors=list(map(int,np.argsort(live[:,1])[::-1][:4])),
                      layer_routing_changed=[v["route_changed"]/(n+len(docs)) for v in layers],
                      quartile_oversized_fraction=(q[:,5]/q[:,0]).tolist(),quartile_direct_ratio=(q[:,4]/q[:,1]).tolist())
    pairs={}
    for a,b in (("mean","plain"),("mean_cr","plain"),("mean_dual","dual"),("mean_dual","mean"),("mean_cr","mean"),("shared","plain")):
        x=loss[a]-loss[b];bs=x[draw].sum(1)/tokens[draw].sum(1)
        pairs[a+" minus "+b]=dict(nll=x.sum()/n,paired95=np.quantile(bs,[.025,.975]).tolist())
    save(OUT/"summary.json",dict(scope="post-hoc on 12 previously used development articles only",roles=results,paired=pairs,
                                 resamples=16000,seed=41034,targets=int(n)))
    return results,pairs,n
if __name__=="__main__":
    a,p,n=report()
    print("targets",n)
    for k,d in a.items():
        print(k,round(d["nll"],4),round(d["routes"],3),d.get("direct_to_source"),d.get("zero_nonconstant"),d.get("scales"))
    print(p)
