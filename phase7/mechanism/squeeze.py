"""Descriptive, paired rate-factor fits and diagnostics. Every bootstrap draw resamples whole titles."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BITS=[2,3,4]
X=4.**(2-np.array(BITS))
DRAWS=10000


def read(p):return json.loads(p.read_text())


def assemble(m,source):
    provenance={}
    def get(p):
        with p.open("rb") as f:provenance[str(p.relative_to(ROOT))]=hashlib.file_digest(f,"sha256").hexdigest()
        return read(p)
    if source=="history":
        directory=ROOT/"phase6/quality/results"/m/"confirmation"
        def rows(key):
            return [r for p in sorted(directory.glob("batch*-"+key+".json")) for r in get(p)["rows"]]
        pairs=[("rotated2","predictive2"),
               ("p3ordinary3","p3stateless3") if m=="olmoe" else ("fit3","fitpredict3"),
               ("fit4","fitpredict4")]
        count="n"
    elif source=="matched":
        directory=HERE/"matched"/m
        def rows(key):return [r for p in sorted(directory.glob("batch*.json")) for r in get(p)["rows"][key]]
        pairs=[(f"fp8_ordinary{b}",f"fp8_pred{b}") for b in BITS]
        count="tokens"
    else:
        assert (ROOT/"phase7/design/looks/look00064.json").exists()
        directory=ROOT/"phase7/frontier/results"/m
        def rows(key):return [r for j in range(8) for r in get(directory/f"batch{j:05d}.json")["arms"][key]]
        pairs=[("fp8_ordinary3","fp8_pred3"),("fp8_ordinary4","fp8_pred4")]
        count="tokens"
    docs=rows(pairs[0][0])
    assert len(set(r["cluster"] for r in docs))==len(docs)>0
    n=np.array([r[count] for r in docs])
    if source=="matched":
        folder=ROOT/"phase6/sideinfo/results"
        base=[r for j in range(3) for r in get(folder/(("" if m=="olmoe" else "granite-")+f"dev-{j}.json"))["rows"]["fp8_grouped"]["items"]]
        base_name="FP8 dispatch, grouped BF16 return (sealed identical development inputs)"
    else:
        base_name="native" if source=="history" else "fp8_fp8"
        base=rows(base_name)
    assert [(r['id'],r[count]) for r in docs]==[(r['id'],r[count]) for r in base]
    baseline=np.array([r["nll_sum"] for r in base])
    losses=[];energy=[];residual=[];routes=[];ordinary_damage=[];predict_damage=[]
    for ordinary,predict in pairs:
        o,p=rows(ordinary),rows(predict)
        for arm in (o,p):
            assert [(r["id"],r[count]) for r in arm]==[(r["id"],r[count]) for r in docs]
        losses.append([a["nll_sum"]-b["nll_sum"] for a,b in zip(o,p)])
        ordinary_damage.append(np.array([a['nll_sum'] for a in o])-baseline)
        predict_damage.append(np.array([a['nll_sum'] for a in p])-baseline)
        if "layers" in o[0]:
            def total(rs,key):return sum(sum(r["layers"][key]) for r in rs)
            residual.append(1-total(p,"prediction_sse")/total(p,"signal_sse"))
            energy.append([sum(a["layers"]["return_error_sse"])-sum(b["layers"]["return_error_sse"]) for a,b in zip(o,p)])
            routes.append(sum(r["route_changed"] for r in p)/sum(r["routes"] for r in p))
    damage=dict(baseline=base_name,ordinary=np.array(ordinary_damage).T,predictive=np.array(predict_damage).T)
    return n,np.array(losses).T,np.array(energy).T,residual,routes,damage,provenance


def summary(n,D,energy,residual,routes,damage,source):
    b=([3,4] if source=="wp1" else BITS)
    x=4.**(2-np.asarray(b))
    y=D.sum(0)/n.sum()
    fit=max(0.,(y@x)/(x@x))
    def loo(x,y):
        out=[]
        for i in range(len(x)):
            idx=np.arange(len(x))!=i
            out.append(x[i]*max(0.,(y[idx]@x[idx])/(x[idx]@x[idx])))
        return out
    rng=np.random.default_rng(73157)
    samples=[]
    for j in range(0,DRAWS,100):
        idx=rng.integers(len(n),size=(min(100,DRAWS-j),len(n)))
        samples.append(D[idx].sum(1)/n[idx].sum(1)[:,None])
    bank=np.concatenate(samples)
    params=np.maximum(0.,bank@x/(x@x))
    def ci(a):return np.quantile(a,[.025,.975],axis=0).T.tolist()
    gaps=y-fit*x
    obj=dict(widths=b,n_articles=len(n),targets=int(n.sum()),positive_means_prediction_better=True,
             benefit_nats=y.tolist(),benefit_article_CI95=ci(bank),
             coefficient=fit,coefficient_CI95=ci(params),predicted=(fit*x).tolist(),errors=gaps.tolist(),
             errors_CI95=ci(bank-params[:,None]*x),RMSE=float(np.sqrt(np.mean(gaps**2))),
             leave_one_width_out=loo(x,y),decrease_per_additional_bit=(y[:-1]/y[1:]).tolist(),
             adjacent_excess_over_fourfold=(y[1:]-.25*y[:-1]).tolist(),
             adjacent_excess_CI95=ci(bank[:,1:]-.25*bank[:,:-1]))
    assert np.allclose(damage["ordinary"]-damage["predictive"],D)
    obj["damage_reference"]=damage["baseline"]
    for k in ("ordinary","predictive"):
        delta=damage[k].sum(0)/n.sum()
        a=max(0.,delta@x/(x@x))
        obj[k+"_excess_nll_fit"]=dict(observed=delta.tolist(),coefficient=a,
                                      predicted=(a*x).tolist(),leave_one_width_out=loo(x,delta))
    if energy.size:
        rx=x*np.asarray(residual)
        alpha=max(0.,rx@y/(rx@rx)) if rx@rx else 0.
        obj["explained_energy_fourfold_fit"]=dict(coefficient=alpha,predicted=(alpha*rx).tolist(),
                                                   errors=(y-alpha*rx).tolist(),leave_one_width_out=loo(rx,y))
        # Per-target energy differences include the model's actual perturbed routing.
        e=energy.sum(0)/n.sum()
        w=(e@y)/(e@e) if e@e else 0.
        obj.update(uncentered_explained_signal_fraction=residual,changed_route_fraction=routes,
                   return_SSE_reduction_per_target=e.tolist(),empirical_energy_coefficient=w,
                   energy_leave_one_width_out=loo(e,y),energy_model_residual=(y-w*e).tolist())
    return obj


def main():
    results={};provenance={}
    for m in ("olmoe","granite"):
        results[m]={}
        for s in ("history","matched","wp1"):
            n,y,e,r,route,dmg,files=assemble(m,s)
            results[m][s]=summary(n,y,e,r,route,dmg,s)
            provenance.update(files)
    obj=dict(analysis="exploratory, same articles within model/source, nominal paired 95% intervals",
             benefit="ordinary NLL minus predictive NLL",weights="unweighted least squares across aggregate rate contrasts",
             draws=DRAWS,results=results,inputs=provenance)
    (HERE/"squeeze.json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
