"""Descriptive paired external replication for an actually scored pretrained DeepSeek checkpoint."""
import argparse
import json
import math
from pathlib import Path
import numpy as np

def intervals(rows, native, ix):
    n=np.array([v["n"] for v in rows])
    def estimate(name, denominator=n):
        a=np.array([r[name] for r in rows],dtype=float)
        return np.r_[a.sum()/denominator.sum(),a[ix].sum(axis=1)/denominator[ix].sum(axis=1)]
    def three(a):
        return [float(a[0]),*np.quantile(a[1:],[.025,.975]).tolist()]
    assert [r["id"] for r in rows]==[r["id"] for r in native]
    base=np.array([r["nll_sum"] for r in native])
    ref=np.r_[base.sum()/n.sum(),base[ix].sum(1)/n[ix].sum(1)]
    loss=estimate("nll_sum")
    return dict(targets=int(n.sum()),nll=three(loss),ppl=three(np.exp(loss)),paired_nll_vs_native=three(loss-ref),
        paired_ppl_ratio_vs_native=three(np.exp(loss-ref)),accuracy=three(estimate("correct")),
        logit_rmse=three(np.sqrt(estimate("logit_sse",np.array([r["logit_elements"] for r in rows])))),
        changed_route_fraction=three(estimate("changed_routes",np.array([r["routes"] for r in rows]))),
        return_bytes_per_target=three(estimate("return_B")),dispatch_bytes_per_target=three(estimate("dispatch_B")),
        peak_ledger_bytes=max(r["ledger_B"] for r in rows))

def main():
    p=argparse.ArgumentParser();p.add_argument("scores",type=Path);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();j=json.loads(args.scores.read_text())
    if not j["scope"].startswith("pretrained BF16"):raise SystemExit("This file contains only an operator probe.")
    docs=j["native_controls"];assert all(r["exact_native_logits"] and r["exact_routing"] for r in docs)
    groups={}
    for r in j["rows"]:
        assert r["max_endpoint_error"]==0 and math.isfinite(r["nll_sum"])
        groups.setdefault(r["method"],[]).append(r)
    ref=groups["native"];assert len(ref)==len(docs)==len({r["id"] for r in ref}) and len(ref)>1
    ix=np.random.default_rng(61531).integers(len(ref),size=(20000,len(ref)))
    result={k:intervals(v,ref,ix) for k,v in groups.items()}
    report=dict(scope=j["scope"],revision=j["conditions"]["revision"],freeze=j["freeze"],fit=j["fit_manifest"],documents=j["score_manifest"],
                articles=len(docs),unit="paired article cluster, descriptive 95% percentile intervals",resamples=20000,seed=61531,methods=result)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
if __name__=="__main__":main()
