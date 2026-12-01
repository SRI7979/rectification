"""Read-only audit of the pilot. Writes a new verification record."""
import sys
sys.dont_write_bytecode = True
from pathlib import Path
import csv
import hashlib
import json
import math
import argparse

import numpy as np
import torch
from torch.nn import functional as F
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT/"olmoe"))
from evaluate import load_model, fingerprint_inputs
from communication import ForwardState, instrument


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_files():
    manifest = json.loads((HERE/"pilot.sha256.json").read_text())
    assert all(digest(ROOT/name) == h for name,h in manifest.items())
    return len(manifest)


def readcsv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def verify_saved():
    directory = ROOT/"olmoe/results"
    rows, windows = [readcsv(directory/n) for n in ("metrics.csv", "windows.csv")]
    native = np.load(directory/"traces/native-0-0.npz")["experts"]
    assert len(rows)==29 and len(windows)==464
    for r in rows:
        mode,g,b=r["mode"],int(r["ranks"]),int(r["bits"])
        with np.load(directory/f"traces/{mode}-{g}-{b}.npz") as trace:
            ids, weights = trace["experts"],trace["weights"]
        assert ids.shape == weights.shape == (16,16,128,8)
        assert (ids < 64).all() and np.isfinite(weights).all() and (weights>0).all()
        assert (np.diff(np.sort(ids,axis=-1).astype(int),axis=-1)>0).all()
        changed=(np.sort(ids,axis=-1)!=np.sort(native,axis=-1)).any(axis=-1).mean()
        np.testing.assert_allclose(changed,float(r["route_set_changed"]),atol=1e-8)
        w=[x for x in windows if (x["mode"],x["ranks"],x["bits"])==(mode,str(g),str(b))]
        nll=np.mean([float(x["nll"]) for x in w])
        np.testing.assert_allclose([math.exp(nll),np.mean([float(x["next_token_accuracy"]) for x in w]),
                                   np.sqrt(np.mean([float(x["logit_mse"]) for x in w]))],
                                   [float(r[k]) for k in ("perplexity","next_token_accuracy","logit_rmse")],rtol=1e-12)
        if g:
            seen=set(); remote=local=revisits=0
            for layer in ids.reshape(16,-1,8):
                active=np.unique(np.arange(len(layer))[:,None]*g+layer//(64//g))
                mask=(active%g)!=(active//g)%g
                keys=set(active[mask].tolist());remote+=len(keys);local+=(~mask).sum()
                revisits+=len(keys & seen);seen.update(keys)
            assert [remote,local,revisits]==[int(r[k]) for k in ("remote_groups","local_groups","revisits")]
            assert int(r["theoretical_return_bytes"])==remote*(2048*b//8+256 if b else 4096)
            assert int(r["ledger_bytes"])==(2048*g*2048*4 if mode=="ledger" else 0)
    assert len(readcsv(directory/"grouped_parity.csv"))==48
    assert max(float(x["max_bound_fraction"]) for x in readcsv(directory/"grouped_parity.csv"))<1
    for pair in readcsv(directory/"paired.csv"):
        w=[[float(x["nll"]) for x in windows if x["mode"]==m and x["ranks"]==pair["ranks"]
            and x["bits"]==pair["bits"]] for m in ("plain","ledger")]
        delta=np.subtract(w[1],w[0])
        draws=np.random.default_rng(1729).integers(16,size=(10000,16))
        np.testing.assert_allclose(np.r_[delta.mean(),np.quantile(delta[draws].mean(1),[.025,.975])],
            [float(pair[k]) for k in ("ledger_minus_plain_nll","window_bootstrap_lo","window_bootstrap_hi")],atol=1e-12)
    return rows


@torch.inference_mode()
def main(cache,out):
    report={"immutable_files":verify_files()}
    rows=verify_saved()
    root=ROOT/"olmoe/results"
    manifest=json.loads((root/"manifest.json").read_text())
    assert fingerprint_inputs(cache)==manifest["input_file_sha256"]
    torch.set_num_threads(4)
    model=load_model(cache,torch.device("cpu"))
    inputs=torch.from_numpy(np.load(root/"input_ids.npy"))
    runs=[]
    for mode,g,b in [("native",0,0),("off",0,0),("plain",8,4),("ledger",8,4),("ledger",32,2)]:
        state=ForwardState(mode,g,b)
        with instrument(model,state):
            y=model(inputs,use_cache=False).logits
        if mode=="native": native=y
        if mode=="off": assert torch.equal(y,native)
        trace=np.load(root/f"traces/{mode}-{g}-{b}.npz")
        np.testing.assert_array_equal(torch.stack(state.ids).reshape(trace["experts"].shape),trace["experts"])
        np.testing.assert_array_equal(torch.stack(state.gates).reshape(trace["weights"].shape),trace["weights"])
        reference=next(r for r in rows if (r["mode"],r["ranks"],r["bits"])==(mode,str(g),str(b)))
        # Independent float64 logsumexp and target gather, and error sum over scored logits.
        loss=sse=0.;correct=0
        for a,z,seq in zip(y,native,inputs):
            a=a[:-1].double()
            loss+=(a.logsumexp(1)-a[range(len(a)),seq[1:]]).sum().item()
            sse+=(a-z[:-1].double()).square().sum().item()
            correct+=(a.argmax(1)==seq[1:]).sum().item()
        n=inputs.shape[0]*(inputs.shape[1]-1)
        val=[loss/n,math.sqrt(sse/(n*y.shape[-1])),correct/n]
        diff=np.abs(np.subtract(val,[float(reference[k]) for k in ("mean_nll","logit_rmse","next_token_accuracy")]))
        print("reference", [reference[k] for k in ("mean_nll","logit_rmse","next_token_accuracy")], "observed",val,"diff",diff,flush=True)
        nll32=np.mean([F.cross_entropy(a[:-1].float(),seq[1:]).item() for a,seq in zip(y,inputs)])
        print("pilot scorer on fresh logits", nll32, flush=True)
        assert abs(nll32-float(reference["mean_nll"]))<1e-10
        assert diff[0]<.0002 and max(diff[1:])<2e-6
        runs.append(dict(mode=mode,ranks=g,bits=b,mean_nll=val[0],rmse=val[1],accuracy=val[2],
                         pilot_scorer_nll=nll32, max_metric_discrepancy=max(diff),all_ids_and_gates_equal=True))
        print(mode,g,b,val,flush=True)
        (out.with_suffix(".progress.json")).write_text(json.dumps(runs,indent=2))
    report.update(trace_runs_verified=29,paired_intervals_verified=12,window_rows_checked=464,
                  weight_hashes_match=True,native_off_bitwise_equal=True,reruns=runs)
    with out.open("x") as f: json.dump(report,f,indent=2)
    out.with_suffix(".progress.json").unlink(missing_ok=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cache",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();main(a.cache,a.out)
