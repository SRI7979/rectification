"""Seal model, calibration, development evidence and estimands before sampling final articles."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import hashlib
import json
import math
from statistics import NormalDist
import numpy as np
from environment4 import HERE4,ROOT4,P3,V1,RESULT,CACHE4,filehash,read,locked,prior_manifest,seed_model
from documents4 import make_wiki,arc
from study4 import Arm4,roles,item_nll,uniq,run

ARC_ROLES=("native","primary","ordinary","matched","single","dual","frozen_cr")
FAMILY=("ordinary","single","dual")
def digest(items):return hashlib.sha256(json.dumps(items,sort_keys=True).encode()).hexdigest()

def check_run(path,arm,items):
    rec=read(path)
    assert rec["arm"]==asdict(arm) and rec["input_sha256"]==digest(items),path
    assert [(d["id"],d["cluster"],d["tokens"]) for d in rec["items"]]==[(d["id"],d["cluster"],len(d["ids"])-1) for d in items],path
    return rec

def bind_files():
    sources=("PROTOCOL.md","environment4.py","documents4.py","wire4.py","live4.py","study4.py","gate4.py",
             "confirm4.py","analysis4.py","verify4.py","attribution.py","attribution_bias.py","attribution_protocol.md",
             "cost4.py","prediction.py","prediction_fit.py","prediction_capture.py","prediction_api.py","prediction_protocol.md")
    artifacts=[HERE4/k for k in sources]+[HERE4/"attribution_results/decoder.pt"]
    artifacts+=list((HERE4/"prediction_results").glob("layer??.json"))
    artifacts.extend(HERE4/"prediction_results"/f for f in ("capture.json","feasibility.json","full_precision_model_parity.json","endpoint_checks.json","replay.json","cpu_cost.json"))
    artifacts.extend(HERE4/"attribution_results"/f for f in ("decoder_bench.json","delay_trace.json","bias_trace.json","live_audit.json"))
    for name in read(RESULT/"predict_gate.json")["promoted"]:
        paths=sorted((HERE4/"prediction_results/models"/name).glob("*.safetensors"))
        assert len(paths)==16;artifacts+=paths
    evidence=[RESULT/f"{name}.json" for name in ("fit","dev","select","prior","predict_gate","cost")]
    for stage in ("dev","dev_extra","select"):
        plan=read(RESULT/(stage+"_plan.json"));evidence.append(RESULT/(stage+"_plan.json"))
        docs=read(RESULT/("select.json" if stage=="select" else "dev.json"))["items"]
        assert plan["item_ids"]==[i["id"] for i in docs]
        for row in plan["arms"]:
            a=Arm4(**row);p=RESULT/stage/(a.key+".json")
            check_run(p,a,docs);evidence.append(p)
    return {"source/"+str(p.relative_to(HERE4)):filehash(p) for p in artifacts}|{"evidence/"+str(p.relative_to(RESULT)):filehash(p) for p in evidence}

def power(arms):
    estimates={}
    for k in FAMILY:
        if arms[k]!=arms["primary"]:
            diff=item_nll("select",arms["primary"])-item_nll("select",arms[k])
            estimates[k]=float(np.std(diff,ddof=1))
    sd=max(estimates.values(),default=0.)
    z=NormalDist().inv_cdf(1-.05/6);target=.01
    multiplier=z+NormalDist().inv_cdf(.8)
    required=math.ceil((multiplier*sd/target)**2)
    n=max(64,min(160,required))
    delta=target*math.sqrt(n)/sd if sd else 0.
    approx_power=(1-NormalDist().cdf(z-delta)+NormalDist().cdf(-z-delta)) if sd else None
    return dict(sd_by_comparator=estimates,largest_paired_sd=sd,relevant_difference=target,z_critical=z,
                required=required,planned=n,detectable_at_planned=sd*multiplier/math.sqrt(n),
                approximate_two_sided_power=approx_power)

def freeze():
    path=RESULT/"freeze.json"
    assert read(RESULT/"prior.json")==prior_manifest()
    arms=roles();p3=read(P3/"results/freeze.json")
    spec=dict(roles={k:asdict(a) for k,a in arms.items()},power=power(arms),bindings=bind_files(),
              model_revision=p3["model_revision"],weight_hashes=p3["weight_hashes"],batch_size=8,
              primary_split="confirm",principal_family=list(FAMILY),arc_roles=list(ARC_ROLES),
              bootstrap_seed=41004,resamples=16000,bf16_margin=math.log(1.02),dual_margin=.01)
    stamp=read(path)["utc"] if path.exists() else datetime.now(timezone.utc).isoformat()
    locked(path,dict(utc=stamp,**spec))
    return read(path)
def verify_lock():
    lock=read(RESULT/"freeze.json")
    for k,h in lock["bindings"].items():
        category,p=k.split("/",1)
        assert filehash((HERE4 if category=="source" else RESULT)/p)==h,p
    return lock
def materialize():
    lock=verify_lock()
    for name,h in lock["weight_hashes"].items():assert filehash(CACHE4/name)==h,name
    make_wiki(True,lock["power"]["planned"]);arc()
    assert len({read(RESULT/f"{stage}.json")["source_sha256"] for stage in ("fit","dev","select","confirm")})==1
    docs={k:read(RESULT/f"{k}.json")["items"] for k in ("fit","dev","select","confirm","arc")}
    titles=[r["cluster"] for k in ("fit","dev","select","confirm") for r in docs[k]]
    assert len(titles)==len(set(titles))
    olds=set()
    for path in [*V1.glob("results/*_inputs.json"),*P3.glob("results/*_inputs.json")]:
        olds.update(tuple(r["ids"]) for r in read(path)["items"])
    olds.update(tuple(seq) for seq in np.load(ROOT4/"olmoe/results/input_ids.npy").tolist())
    seqs=[tuple(x["ids"]) for dataset in docs.values() for x in dataset]
    assert len(seqs)==len(set(seqs)) and not set(seqs)&olds
    # Also catch an exact reproduction of any retained old window as a subsequence.
    from collections import defaultdict
    by_len=defaultdict(set)
    for seq in seqs:by_len[len(seq)].add(seq)
    for n,targets in by_len.items():
        assert not any(o[j:j+n] in targets for o in olds for j in range(len(o)-n+1))
    previous_arc={r["id"] for p in (P3/"results/arc_challenge_inputs.json",V1/"results/arc_inputs.json") for r in read(p)["items"]}
    assert not previous_arc&{r["id"] for r in docs["arc"]}
    from documents4 import articles
    import pyarrow.parquet as pq
    prev_titles={title for name in ("test.parquet","validation.parquet") for title in articles(pq.read_table(CACHE4/name)["text"].to_pylist())}
    assert not prev_titles&set(titles)
    locked(RESULT/"split_audit.json",dict(sha256={k:filehash(RESULT/f"{k}.json") for k in docs},sizes={k:len(v) for k,v in docs.items()},
                  historical_sequences=len(olds),previous_wiki_titles=len(prev_titles),previous_arc_items=len(previous_arc),
                  shared_titles=0,shared_input_sequences=0,previous_arc_ids_reused=0,
                  freeze_sha256=filehash(RESULT/"freeze.json")))
def batches(split):
    rows=read(RESULT/f"{split}.json")["items"]
    if split=="arc":rows=sorted(rows,key=lambda r:(len(r["ids"]),r["id"]))
    return [rows[j:j+8] for j in range(0,len(rows),8)]
def eval_split(split):
    lock=verify_lock(); audit=read(RESULT/"split_audit.json")
    for name,h in lock["weight_hashes"].items():assert filehash(CACHE4/name)==h,name
    assert audit["freeze_sha256"]==filehash(RESULT/"freeze.json") and audit["sha256"][split]==filehash(RESULT/f"{split}.json")
    roles={k:Arm4(**v) for k,v in lock["roles"].items() if split!="arc" or k in ARC_ROLES}
    model=seed_model(CACHE4)
    for j,items in enumerate(batches(split)):
        dest=RESULT/split/f"batch{j:02d}"
        run(model,items,uniq(roles.values()),dest)
        for a in set(roles.values()):check_run(dest/(a.key+".json"),a,items)
    locked(RESULT/(split+"_complete.json"),dict(input_sha256=audit["sha256"][split],
                  freeze_sha256=audit["freeze_sha256"],roles=list(roles)))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("freeze","inputs","confirm","arc"));s=p.parse_args().stage
    if s=="freeze":print(freeze()["power"])
    elif s=="inputs":materialize()
    else:eval_split(s)
