"""Prospective clustered noninferiority power planning from sealed Phase 6 data only."""
from statistics import NormalDist
import math
import numpy as np
from common import ALPHA, HERE, MARGIN, MODELS, ROOT, locked, read, sha

Q = ROOT/"phase6/quality/results"
S = ROOT/"phase6/sideinfo/results"
NORMAL = NormalDist()
SOURCES = {}


def load(p):
    SOURCES[str(p.relative_to(ROOT))] = sha(p)
    return read(p)


def qrows(m, stage, arm):
    return {r["id"]:(r["nll_sum"],r["n"]) for f in sorted((Q/m/stage).glob(f"batch*-{arm}.json")) for r in load(f)["rows"]}


def dispatch(m, arm, stage):
    archive = (sorted((S/"secondary").glob("batch*.json")) if stage=="confirmation"
               else sorted(S.glob(("granite-" if m=="granite" else "")+"dev-*.json")))
    out={}
    for f in archive:
        r=load(f)
        items=r["arms"][arm] if stage=="confirmation" else r["rows"][arm]["items"]
        out.update({i["id"]:(i["nll_sum"],i["tokens"]) for i in items})
    return out


def sd(x,y,common_native=None):
    ids=sorted(x.keys() & y.keys())
    if common_native is not None:
        q,d=common_native
        ids=[i for i in ids if q[i][1]==d[i][1] and abs(q[i][0]-d[i][0])<=2e-5]
    assert len(ids)>1
    assert all(x[i][1]==y[i][1] for i in ids)
    n=np.array([x[i][1] for i in ids])
    v=np.array([x[i][0]-y[i][0] for i in ids])
    mu=v.sum()/n.sum()
    return dict(articles=len(n),targets=int(n.sum()),delta=float(mu),sd=float(((v-n*mu)/n.mean()).std(ddof=1)))


def n_for(sigma,margin,alpha,power):
    # Twenty percent inflation handles finite-pilot planning sensitivity, not guaranteed coverage.
    n=(sigma*(NORMAL.inv_cdf(1-alpha)+NORMAL.inv_cdf(power))/margin)**2
    return max(128,8*math.ceil(1.2*n/8))


def main():
    out={}
    for m in MODELS:
        stage="confirmation" if m=="olmoe" else "dev"
        joint=dispatch(m,"fp8_fp8",stage)
        native=dispatch(m,"native",stage)
        qnative=qrows(m,stage,"native")
        all_native=qrows(m,"confirmation","native")
        fp8_native=sd(joint,native)
        panel={}
        for b,arms,full in [(4,["fit4","fitpredict4"],["fit4","fitpredict4"]),(3,["p3ordinary3","p3stateless3"],["p3ordinary3","p3temporal3"])]:
            direct={arm:sd(qrows(m,stage,arm),joint,(qnative,native)) for arm in arms}
            indirect={arm:sd(qrows(m,"confirmation",arm),all_native) for arm in full}
            # Granite's side-information study and rate study retokenized some articles differently.
            # Add historical SD estimates via the L2 triangle inequality for a conservative dispersion proxy.
            if m=="granite":
                sigma=max(max(x["sd"] for x in direct.values()),fp8_native["sd"]+max(x["sd"] for x in indirect.values()))
            else:
                sigma=max(x["sd"] for x in direct.values())
            panel[str(b)] = dict(exact_native_matched_panel=direct,within_rate_study_vs_native=indirect,
                                 planning_sd=sigma,fixed_n=n_for(sigma,MARGIN,ALPHA,.9))
        out[m]=dict(rates=panel,fp8_vs_native=fp8_native)
    proxy=sd(dispatch("olmoe","bf16_both_bf16_products","dev"),dispatch("olmoe","bf16_shared32_single","dev"))
    rate_n={str(b):max(x["rates"][str(b)]["fixed_n"] for x in out.values()) for b in (4,3)}
    n3=rate_n["3"];n4=rate_n["4"]
    e=64;looks=set(rate_n.values())
    while e<max(n3,n4):
        looks.add(e);e*=2
    for m in MODELS:
        for b,p in out[m]["rates"].items():
            n=p["fixed_n"]
            p["nominal_power_at_assumed_gap"]={str(gap):NORMAL.cdf((MARGIN-gap)*math.sqrt(n)/p["planning_sd"]-NORMAL.inv_cdf(1-ALPHA)) for gap in (0.,.0025,MARGIN)}
    design=dict(models=out,rate_n=rate_n,looks=sorted(looks),wp3_n=n4,wp3_olmoe_rounding_proxy=proxy,
                wp3_sensitivity_sd_at_80pct=.003*math.sqrt(n4)/(NORMAL.inv_cdf(.975)+NORMAL.inv_cdf(.8)),
                margin=MARGIN,design_alt=0.,alpha_per_arm=ALPHA,desired_per_model_power=.90,
                desired_joint_NI_lower_bound=.80,planning_inflation=1.2,phase6_sources=SOURCES)
    locked(HERE/"power.json",design)
    print(rate_n,sorted(looks),"WP3",n4,flush=True)


if __name__=="__main__":main()
