"""Verify split identity and reproduce all E2 decoder tables from FIT files alone."""
from collections import Counter
import json
from pathlib import Path
import unicodedata

import numpy as np
import torch

from diagnose import ARCH, Experts, Keys, OUT, ROOT, sample, weights
from policies import read, write


def name(s):return " ".join(unicodedata.normalize("NFKC",s.strip().strip("=").strip()).casefold().split())


def title_audit():
    p4=ROOT/"phase4/results"
    panels={s:read(p4/f"{s}.json")["items"] for s in ("fit","dev")}
    panels["fresh_inputs"]=read(ROOT/"phase8/design/confirmation.json")["items"]
    panels["robust_inputs"]=[r for c in (512,2048) for r in read(ROOT/f"phase8/design/robust{c}.json")["items"]]
    panels["code_inputs"]=read(ROOT/"phase8/design/code.json")["items"]
    # All comparisons use title metadata and token sequences only, prior to numerical outcomes.
    titles={s:{name(r["cluster"]) for r in rows} for s,rows in panels.items()}
    spans={s:{tuple(r["ids"][i:i+32]) for r in rows for i in range(len(r["ids"])-31)}
           for s,rows in panels.items()}
    checks={}
    for left in ("fit","dev"):
        for right in panels:
            if left==right:continue
            key=tuple(sorted((left,right)))
            if "|".join(key) in checks:continue
            count=len(titles[left]&titles[right]);dup=len(spans[left]&spans[right])
            assert count==0 and dup==0,(key,count,dup)
            checks["|".join(key)]={"coincident_normalized_titles":count,"coincident_32_token_spans":dup}
    physical=read(ROOT/"phase8/codec/dev/articles.json")["items"]
    assert [(x["id"],x["cluster"],x["ids"]) for x in panels["dev"]]==[(x["id"],x["cluster"],x["ids"]) for x in physical]
    return {"title_counts":{s:len(v) for s,v in titles.items()},"comparisons":checks,
            "live_development_articles_match_historical_ids_titles_tokens":True}


def refit(model):
    ex=Experts(model);table=read(OUT/f"{model}_tables.json");num=0
    for layer in range(ARCH[model][0]):
        # This call only opens the archived FIT file. The DEV code histograms and losses
        # are deliberately inaccessible to this replay of the two fixed-step table models.
        rec,sha=sample(model,"fit",layer)
        assert set(Counter(rec["document"].tolist()).values())=={2} and len(rec["document"].unique())==48
        k=Keys(rec,ARCH[model][1]); hidden,targets=ex.evaluate(layer,rec,k,["fp8"])
        pred=k.predict(hidden["fp8"],weights(model,"shared32",layer))
        row=table["layers"][layer]
        assert row["fit_archive_sha256"]==sha
        for mode,innovation in (("ordinary",targets["fp8"]),("predict",targets["fp8"]-pred)):
            source=innovation.numpy()
            # Match the registered input precision: square FP32, reduce FP64, round step to FP32.
            rms=np.sqrt(np.mean(np.square(source),dtype=np.float64))
            candidates=[np.float32(max(rms*(4+i)/32,1e-30)) for i in range(33)]
            select=lambda step: np.clip(np.rint(source/step),-8,7)
            def loss(step):
                return np.mean(np.square(source-select(step)*step),dtype=np.float64)
            step=min(candidates,key=lambda step:(loss(step),step))
            idx=(select(step)+8).astype(np.uint8)
            counts=np.bincount(idx.ravel(),minlength=16)
            # Exact-rational largest-remainder allocation with deterministic symbol ties.
            scaled=counts*1008
            integer=scaled//counts.sum()
            rem=scaled%counts.sum()
            for s in sorted(range(16),key=lambda s:(-rem[s],s))[:1008-int(integer.sum())]:
                integer[s]+=1
            assert float(step)==row["mode"][mode]["step"]
            assert (integer+1).tolist()==row["mode"][mode]["freq"]
            num+=1
    return {"layers":len(table["layers"]),"verified_fixed_step_and_frequency_tables":num,
            "fit_articles_per_layer":48,"positions_per_fitting_article":2}


if __name__=="__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        report={"metadata":title_audit(),"fit_only_replay":{m:refit(m) for m in ARCH}}
    write(OUT/"separation.json",report)
    print(report["fit_only_replay"])
