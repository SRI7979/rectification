"""Immutable historical bindings, initial systems candidates and distinct validation articles."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
P4=ROOT/"phase4"
sys.dont_write_bytecode=True
sys.path.insert(0,str(P4))
from environment4 import CACHE4,read,locked,filehash
from study4 import fitted,rotated,cr,dual,single,wide,grouped
from dataclasses import replace

def verify_previous():
    expected=read(P4/"results/prior.json")|{"phase4/"+k:v for k,v in read(P4/"sha256.json")["sha256"].items()}
    expected["phase4/sha256.json"]=filehash(P4/"sha256.json")
    existing={str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file() and not p.is_relative_to(HERE)}
    if existing!=set(expected):raise ValueError("Prior tree membership changed")
    for name,digest in expected.items():
        if filehash(ROOT/name)!=digest:raise ValueError(name)
    return expected

def registry():
    lock=read(P4/"results/freeze.json")["roles"]
    proposed=replace(single(fitted,.3),prediction="shared32")
    all_arms=dict(grouped_bf16=grouped,fitted2=fitted,rotated2=rotated,phase3_cr=cr(fitted),
                  rotated_dual=dual(rotated),shared32_plain=replace(fitted,prediction="shared32"),
                  shared32_single=proposed,shared32_cr=replace(cr(fitted),prediction="shared32"),
                  wide3_cr=cr(wide),wide3_plain=wide)
    assert asdict(proposed)==lock["primary"] and asdict(cr(wide))==lock["wide_three_bit"]
    return all_arms

def freeze():
    expected=verify_previous()
    locked(HERE/"results/prior.json",expected)
    cfg={k:asdict(a) for k,a in registry().items()}
    locked(HERE/"results/candidates.json",dict(arms=cfg,exploratory=["shared32_cr"],
          higher_rate_selection="Phase 4 independent selection among wide3 CR and ordinary; plain included as rate-matched control.",
          phase4_freeze=filehash(P4/"results/freeze.json"),prior_manifest=filehash(HERE/"results/prior.json"),
          deployment="Little-endian 16-byte Phase 3 header; job manifest chooses predictor; bit 2 denotes bypass; bit 3 denotes half-prediction if used.",
          untouched="48 independent WikiText train articles, 64-token spans, excluded all previous article allocations and historical test/validation titles; seed 51045."))

def sample(path):
    """Call only after recording development decisions."""
    from documents4 import articles
    import numpy as np
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    choice=HERE/"algorithms"/"freeze.json"
    if not choice.exists():raise ValueError("Seal algorithm development before materializing validation articles")
    src=CACHE4/"phase4-wiki-train.parquet"
    assert filehash(src)==read(P4/"results/fit.json")["source_sha256"]
    prior=set()
    for fn in ("validation.parquet","test.parquet"):
        prior.update(articles(pq.read_table(CACHE4/fn)["text"].to_pylist()))
    for stage in ("fit","dev","select","confirm"):
        prior.update(x["cluster"] for x in read(P4/f"results/{stage}.json")["items"])
    all_docs=articles(pq.read_table(src)["text"].to_pylist())
    rng=np.random.default_rng(51045)
    names=sorted(k for k,v in all_docs.items() if k not in prior and len(v)>=1500)
    tok=AutoTokenizer.from_pretrained(CACHE4,local_files_only=True)
    items=[]
    for ix in rng.permutation(len(names))[:48]:
        name=names[ix];text=all_docs[name]
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
        start=int(rng.integers(len(enc["input_ids"])-63))
        end=start+64
        items.append(dict(cluster=name,id=f"p5-{ix}-{start}",offset=start,ids=enc["input_ids"][start:end],
                          text=text[enc["offset_mapping"][start][0]:enc["offset_mapping"][end-1][1]]))
    assert len({d["cluster"] for d in items})==48 and not prior.intersection(d["cluster"] for d in items)
    locked(path,dict(items=items,source_sha256=filehash(src),algorithm_freeze=filehash(choice),seed=51045,
                     prior_titles=len(prior),eligible_new_articles=len(names)))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("freeze","validation","verify"))
    a=p.parse_args().action
    if a=="freeze":freeze()
    elif a=="validation":sample(HERE/"inputs/validation.json")
    else:assert verify_previous()==read(HERE/"results/prior.json")
