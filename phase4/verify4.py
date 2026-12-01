"""Independently aggregate published scores/packets and verify SHA-256 evidence and selection."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from environment4 import HERE4,ROOT4,RESULT,CACHE4,read,locked,filehash,prior_manifest
from confirm4 import freeze,verify_lock
from wire4 import Arm4
def rowfile(name):
    with (RESULT/name).open() as f:return list(csv.DictReader(f))
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=1e-10,abs_tol=1e-10),(a,b)
def verify(everything=False):
    prior=prior_manifest();lock=freeze();assert lock==verify_lock()
    audit=read(RESULT/"split_audit.json")
    for name,h in audit["sha256"].items():assert filehash(RESULT/(name+".json"))==h
    rows=rowfile("summary.csv");by={};item_scores={};nfiles=0;nsends=0
    for summary in rows:
        stage=summary["split"];arm=Arm4(**lock["roles"][summary["roles"].split("|")[0]])
        gold=read(RESULT/(stage+".json"))["items"]
        if stage=="arc":gold=sorted(gold,key=lambda r:(len(r["ids"]),r["id"]))
        paths=sorted((RESULT/stage).glob("batch*/"+arm.key+".json"));assert len(paths)==math.ceil(len(gold)/8)
        ds=[r for p in paths for r in read(p)["items"]];nfiles+=len(paths)
        assert [x["id"] for x in ds]==[x["id"] for x in gold]
        targets=sum(x["tokens"] for x in ds); ce=math.fsum(x["nll_sum"] for x in ds)
        close(ce/targets,summary["nll"]);close(math.exp(ce/targets),summary["ppl"])
        close(sum(x["correct"] for x in ds)/targets,summary["accuracy"])
        close(math.sqrt(math.fsum(x["logit_sse"] for x in ds)/sum(x["n_logits"] for x in ds)),summary["logit_rmse"])
        close(sum(x["route_changed"] for x in ds)/sum(x["route_total"] for x in ds),summary["routing_change"])
        assert all(x["layer_changed"][0]==0 for x in ds)
        if stage=="arc":
            close(sum(x["task_correct"] for x in ds)/len(ds),summary["choice_accuracy"])
            close(math.fsum(x["task_nll"] for x in ds)/len(ds),summary["choice_nll"])
        if arm.method!="native":
            groups=2048//arm.group
            codes=2048*arm.bits//8 if arm.bits else 4096
            meta=0 if not arm.bits else groups*((1 if arm.param=="e5m2" else 2)+(2 if arm.codec in ("offset","minmax") else 0))
            sends=sum(sum(x["layers"]["remote"]) for x in ds);nsends+=sends
            for label,k in (("payload",codes),("scales",meta),("header",16),("encoded_bytes",codes+meta+16)):
                assert all(v==s*k for x in ds for s,v in zip(x["layers"]["remote"],x["layers"][label]))
            close(sends*(codes+meta+16),summary["return_bytes"])
            if arm.prediction:assert all(sum(x["layers"]["endpoint_disagreement_sse"])==0 for x in ds)
        for role in summary["roles"].split("|"):
            by[stage,role]=summary
            if stage=="confirm":
                item_scores[role]=[i["nll_sum"]/i["tokens"] for i in sorted(ds,key=lambda x:x["cluster"])]
                assert len({i["tokens"] for i in ds})==1
    pairs=rowfile("paired.csv")
    assert {r["rhs"] for r in pairs if int(r["primary"])}=={"ordinary","single","dual"}
    n=len(item_scores["primary"])
    resample=np.random.default_rng(lock["bootstrap_seed"]).integers(0,n,(lock["resamples"],n))
    for r in pairs:
        if int(r["primary"]):
            dx=np.asarray(item_scores[r["lhs"]])-np.asarray(item_scores[r["rhs"]])
            sampled=dx[resample].mean(1)
            for field,tail in (("lo95",.025),("hi95",.975),("upper95",.95),("family_lo",.05/6),("family_hi",1-.05/6)):
                close(np.quantile(sampled,tail),r[field])
        stat=r["metric"];lhs=by[r["split"],r["lhs"]];rhs=by[r["split"],r["rhs"]]
        close(float(lhs[stat])-float(rhs[stat]),r["delta"])
        assert float(r["lo95"])<=float(r["hi95"])
        if int(r["identical_configuration"]):assert float(r["lo95"])==float(r["hi95"])==0.
    report=dict(prior_files=len(prior),frozen_files=len(lock["bindings"]),verified_batch_files=nfiles,
          verified_virtual_remote_returns_across_scored_arms=int(nsends),scored_rows=len(rows),
          paired_metric_rows=len(pairs),freeze_sha256=filehash(RESULT/"freeze.json"))
    locked(RESULT/"verification.json",report)
    if everything:
        manifest=HERE4/"sha256.json"
        files={str(p.relative_to(HERE4)):filehash(p) for p in sorted(HERE4.rglob("*")) if p.is_file()
               and "__pycache__" not in p.parts and p.name not in (".DS_Store","sha256.json") and not p.name.endswith(".tmp")}
        locked(manifest,dict(sha256=files))
    print(report)
if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("--seal",action="store_true");verify(arg.parse_args().seal)
