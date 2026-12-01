"""Verify prior artifacts, freeze, selected inputs, all scores and physical payload sizes."""
import argparse
from pathlib import Path
import hashlib
import json
import platform
import sys
import numpy as np
import torch
import transformers
from common import HERE,ROOT,OUT,V1,CACHE,filehash,read,locked
from confirm import freeze,fresh
from codec import Arm,parts

def verify():
    for f,h in read(HERE/"baseline.sha256.json").items():
        if filehash(ROOT/f)!=h:raise ValueError(f)
    lock=freeze(); complete=read(OUT/"complete.json")
    assert complete["freeze_sha256"]==filehash(OUT/"freeze.json")
    arms={Arm(**v) for v in lock["roles"].values()};total=0
    splits={s:(arms,fresh) for s in complete["datasets"]}
    if (OUT/"extra_complete.json").exists():
        from extra import ROLE_NAMES,sample
        assert read(OUT/"extra_complete.json")["freeze_sha256"]==complete["freeze_sha256"]
        for s in ("pg19","arc_challenge"):
            splits[s]=({Arm(**lock["roles"][k]) for k in ROLE_NAMES},sample)
    for split,(split_arms,sampler) in splits.items():
        manifest=read(OUT/(split+"_inputs.json"));assert manifest==sampler(split)
        items=manifest["items"]
        for start in range(0,len(items),12):
            expected=items[start:start+12]
            tag=hashlib.sha256(json.dumps(expected,sort_keys=True).encode()).hexdigest()
            for a in split_arms:
                p=OUT/split/f"batch{start//12:02d}"/(a.key+".json")
                d=read(p);assert d["input_sha256"]==tag and Arm(**d["arm"])==a
                assert [i["id"] for i in expected]==[i["id"] for i in d["items"]]
                for item,x in zip(expected,d["items"]):
                    n=len(item["ids"]);assert x["tokens"]==n-1 and x["n_logits"]==50304*(n-1)
                    assert x["route_total"]==16*n and x["layer_changed"][0]==0
                    assert x["route_changed"]==sum(x["layer_changed"]) and np.isfinite(x["nll_sum"])
                    if a.method=="native":assert x["logit_sse"]==x["route_changed"]==0
                    else:
                        l=x["layers"]
                        assert l["revisits"][0]==l["correction_sse"][0]==0
                        for j in range(16):
                            assert l["encoded_bytes"][j]==l["remote"][j]*sum(parts(a))
                            assert l["remote"][j]>=l["revisits"][j]
                total+=1
    print(f"Prior artifacts, sealed sources and {total} confirmation batch-arm files verified.")
    return total

def final_manifest():
    assert (OUT/"extra_complete.json").is_file()
    checked=verify()
    files=[p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts and p.name!="source_results.sha256.json"]
    manifest=dict(sha256={str(p.relative_to(HERE)):filehash(p) for p in sorted(files)},
                  verified_confirmation_batches=checked,python=sys.version,platform=platform.platform(),
                  torch=torch.__version__,transformers=transformers.__version__,numpy=np.__version__)
    locked(HERE/"source_results.sha256.json",manifest)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seal",action="store_true")
    if p.parse_args().seal:final_manifest()
    else:verify()
