"""Compare the independently implemented, same-panel protocols after both studies finish."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

P=Path(__file__).resolve().parent
Q=P/"quality/results/olmoe"
S=P/"sideinfo/results/secondary"
OUT=P/"results"
LABEL={
    "bf16_grouped":"Grouped BF16", "fp8_fp8":"FP8 / FP8", "fp8_shared32_single":"FP8 / pred. 2b",
    "p3stateless3":"Stateless 3b (912 B)", "p3ordinary3":"Ordinary 3b (912 B)",
    "p3temporal3":"Temporal 3b (912 B)", "temporal3":"Temporal 3b (800 B)",
    "predictive3":"Predictive 3b (800 B)", "rotated2":"Ordinary 2b", "predictive2":"Predictive 2b",
    "fit4":"Ordinary 4b", "fitpredict4":"Predictive 4b", "bf16_shared32_single":"Predictive 2b (dispatch study)",
}


def read(p):
    return json.loads(p.read_text())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def quality(k):
    docs=[]
    for j in range(6):
        b=read(Q/"confirmation"/f"batch{j:03}-{k}.json")
        for r in b["rows"]:
            c=r.get("cost",{})
            docs.append((r["id"],r["n"],r["nll_sum"],c.get("base_dispatch",0),c.get("encoded_bytes",0),c.get("remote",0),r["route_changed"]))
    return docs


def dispatch(k):
    return [(r["id"],r["tokens"],r["nll_sum"],r["dispatch_bytes"],r["return_bytes"],r["messages"],r["route_changed"])
            for j in range(6) for r in read(S/f"batch{j}.json")["arms"][k]]


def pareto(points):
    return [k for k,(x,y) in points.items() if not any((u<=x and v<=y and (u<x or v<y)) for u,v in points.values())]


def main():
    # Wait for the registered analyses to be final before constructing any joined comparisons.
    for f in (Q/"confirmation_summary.json",Q.parent/"granite/confirmation_summary.json",S/"summary.json"):
        assert f.is_file(), f
    spec=read(Q.parent/"freeze.json")["models"]["olmoe"]
    input_hash=digest(Q/"confirmation_inputs.json")
    assert read(S/"freeze.json")["manifest"]==input_hash
    batch_hashes=[]
    for j in range(6):
        original=read(Q/"confirmation"/f"batch{j:03}-native.json")
        assert original["inputs_sha256"]==input_hash
        assert original["batch_sha256"]==read(S/f"batch{j}.json")["input_sha256"]
        batch_hashes.append(original["batch_sha256"])
    ref=quality("native"); ids=[r[0] for r in ref]
    assert len(ids)==len(set(ids))==48
    rows={k:quality(k) for k in spec["arms"]}
    for k in ("bf16_grouped","bf16_shared32_single","fp8_fp8","fp8_shared32_single"):rows[k]=dispatch(k)
    def values(rs):
        assert [r[0] for r in rs]==ids
        return np.asarray([r[1:] for r in rs],dtype=np.float64)
    data={k:values(v) for k,v in rows.items()}
    a=data["native"];b=values(dispatch("native"))
    assert np.array_equal(a[:,0],b[:,0]) and np.allclose(a[:,1],b[:,1],rtol=1e-6,atol=2e-5)
    a,b=data["predictive2"],data["bf16_shared32_single"]
    differences=dict(nll_sum_max_abs=float(np.abs(a[:,1]-b[:,1]).max()),
        byte_max_abs=float(np.abs(a[:,2:4]-b[:,2:4]).max()),message_max_abs=float(np.abs(a[:,4]-b[:,4]).max()),
        route_change_max_abs=float(np.abs(a[:,5]-b[:,5]).max()))
    aligned=np.allclose(a[:,1],b[:,1],rtol=1e-6,atol=2e-5) and np.array_equal(a[:,2:],b[:,2:])
    if aligned:del data["bf16_shared32_single"]
    rng=np.random.default_rng(68112);ix=rng.integers(48,size=(20000,48))
    samples={}
    for k,r in data.items():
        assert np.array_equal(r[:,0],data["native"][:,0])
        n,x,d,u=r[:,:4].T
        def boot(z):
            return np.r_[z.sum()/n.sum(),z[ix].sum(1)/n[ix].sum(1)]
        samples[k]=(boot(x),boot((d+u)/1024),boot(u/1024))
    ref=samples["native"][0];res={}
    def interval(a):
        return [float(a[0]),*np.quantile(a[1:],[.025,.975]).tolist()]
    for k,(n,rate,ret) in samples.items():
        res[k]=dict(relative_perplexity=interval(np.exp(n-ref)),ppl=math.exp(n[0]),total_KiB_per_target=interval(rate),return_KiB_per_target=interval(ret))
    key=spec["primary"];contrasts={}
    for k in (key,"fit4","predictive2","fp8_shared32_single"):
        x,r,_=samples[k];xf,rf,_=samples["fp8_fp8"]
        contrasts[k]=dict(nll_delta=interval(x-xf),both_legs_KiB_delta=interval(r-rf))
    pts={k:(v["total_KiB_per_target"][0],v["relative_perplexity"][0]) for k,v in res.items() if k!="native"}
    front=sorted(pareto(pts),key=lambda k:pts[k][0])
    manifest=dict(protocol=digest(P/"MATCHED.md"),frozen_rate=digest(Q.parent/"freeze.json"),frozen_dispatch=digest(S/"freeze.json"),
        input_manifest_sha256=input_hash,token_batch_sha256=batch_hashes,documents=48,targets=int(data["native"][:,0].sum()),seed=68112,bootstrap=20000,native_nll_max_abs=float(np.abs(data["native"][:,1]-values(dispatch("native"))[:,1]).max()),
        shared_control=differences,deduplicated_shared_control=bool(aligned),statistics=res,contrast_vs_fp8_fp8=contrasts,point_frontier=front)
    (OUT/"matched.json").write_text(json.dumps(manifest,indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(11,5.5),layout="constrained")
    for k,(x,y) in pts.items():
        lo,hi=res[k]["relative_perplexity"][1:];xl,xh=res[k]["total_KiB_per_target"][1:]
        marker={"fp8_fp8":"D","fp8_shared32_single":"^","bf16_grouped":"s"}.get(k,"o")
        ax.errorbar(x,100*(y-1),xerr=[[x-xl],[xh-x]],yerr=[[100*(y-lo)],[100*(hi-y)]],marker=marker,ls="none",
                    label=LABEL.get(k,k),capsize=2,alpha=.9)
    ax.plot([pts[k][0] for k in front],[100*(pts[k][1]-1) for k in front],color="0.35",ls=":",lw=.9,label="Point frontier")
    ax.axhline(2,color="0.35",lw=.8,ls="--",label="2% excess PPL")
    ax.set(xlabel="Dispatch + return (KiB per scored token)",ylabel="Perplexity above native (%)",
           title="OLMoE · joint dispatch and return protocols on the same 48 fresh articles")
    ax.legend(bbox_to_anchor=(1.02,1),loc="upper left",fontsize=8);ax.grid(alpha=.17)
    fig.savefig(OUT/"matched_bytes.png",dpi=180);plt.close(fig)
    print("Common control differences:",differences,"Point frontier:",front)


if __name__=="__main__":
    main()
