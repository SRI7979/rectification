"""Seal development and analysis before materializing untouched confirmation items."""
import argparse
import json
import hashlib
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import re
import sys
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from common import HERE,ROOT,V1,OUT,CACHE,locked,read,filehash,seed_model
from codec import Arm
from live import run_batch
from stages import choose_roles,dedup
from data import WIKI,LAMBADA

def tokenizer_files():
    # Independently checked byte-for-byte against the pinned publisher revision.
    return {"tokenizer_config.json":"4054b570753cfb3a9fa6fe6f8fbcc0dd4e70d9b5976396ec9a28ebeeb682bf91",
            "special_tokens_map.json":"a6188c1e366f8ed715e60ff39c46a8c500fc33508e2affeb23e8c547c5853193"}
def proposal():
    return choose_roles()
def bindings():
    names=("common.py","codec.py","challenge.py","offset.py","calibrate.py","live.py","layers.py","test_layers.py","stages.py","confirm.py","analysis.py","extra.py","mixed.py","PROTOCOL.md",
           "baseline.sha256.json","spatial.py","spatial_oracle.py","spatial_trust.py")
    result={"code/"+n:filehash(HERE/n) for n in names}
    old=read(HERE/"baseline.sha256.json")
    for n,h in old.items():
        if filehash(ROOT/n)!=h:raise ValueError(f"Prior evidence changed: {n}")
    result.update({"evidence/"+str(p.relative_to(OUT)):filehash(p) for p in sorted(OUT.rglob("*.json"))
                  if p.parent.name in ("screen","expanded","ranks","shaping","mixed","challenge") or p.name in
                  ("calibrated.json","trace_screen.json","screen_plan.json","expanded_plan.json","ranks_plan.json","shaping_plan.json","mixed_plan.json","challenge_plan.json","offset_trace.json")})
    for f in ("spatial_results/oracle.json","spatial_results/directions.pt","temporal_results/replay.json","temporal_results/live_summary.json","temporal_core.py","temporal_capture.py","temporal_trace.py","temporal_live.py"):
        if (HERE/f).exists():result[f]=filehash(HERE/f)
    for path in sorted((HERE/"temporal_results/live").glob("*.json")):
        result[str(path.relative_to(HERE))]=filehash(path)
    for f in ("spatial_results/trust.json","transfer_results/summary.json","results/layer_parity.json"):
        if (HERE/f).exists():result[f]=filehash(HERE/f)
    return result
def freeze():
    from mixed import Scheduled
    for phase in ("screen","challenge","expanded","ranks","mixed"):
        plan=read(OUT/(phase+"_plan.json"))
        for spec in plan["arms"]:
            spec=dict(spec)
            if "high_layers" in spec:
                layers=tuple(spec.pop("high_layers"))
                a=Arm(**spec) if spec["method"]=="native" else Scheduled(**spec,high_layers=layers)
            else:a=Arm(**spec)
            d=read(OUT/phase/(a.key+".json"))
            assert d["input_sha256"]==hashlib.sha256(json.dumps(plan["items"],sort_keys=True).encode()).hexdigest()
            assert d["arm"]==json.loads(json.dumps(asdict(a)))
            assert [(r["id"],r["tokens"]) for r in d["items"]]==[(r["id"],len(r["ids"])-1) for r in plan["items"]]
    path=OUT/"freeze.json"
    weights=dict(read(ROOT/"olmoe/results/manifest.json")["input_file_sha256"])
    weights.update(tokenizer_files())
    for name,expected in tokenizer_files().items():
        if filehash(CACHE/name)!=expected:raise ValueError(name)
    record=dict(roles={k:asdict(a) for k,a in proposal().items()},bindings=bindings(),
                model_revision="9b0c1aa87e34a20052389dce1f0cf01da783f654",
                weight_hashes=weights)
    utc=read(path)["utc"] if path.exists() else datetime.now(timezone.utc).isoformat()
    locked(path,dict(utc=utc,**record))
    return read(path)
def fresh(split):
    tok=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)
    items=[]
    if split=="lambada":
        src=CACHE/"rect-lambada-en.parquet"
        rows=pq.read_table(src)["text"].to_pylist()
        old=read(V1/"results/lambada_inputs.json")["items"]
        seen={" ".join(rows[int(i["id"])].split()) for i in old}
        old_ids={int(i["id"]) for i in old};scored={tuple(i["ids"]) for i in old}
        for index in np.random.default_rng(31001).permutation(len(rows)):
            i=int(index);s=rows[i].rstrip();key=" ".join(s.split())
            if i in old_ids or key in seen:continue
            seen.add(key)
            match=re.search(r"\S+$",s)
            enc=tok(s,add_special_tokens=False,return_offsets_mapping=True)
            tail=next(k for k,(_,e) in enumerate(enc["offset_mapping"]) if e>match.start())
            crop=max(len(enc["input_ids"])-128,0)
            ids=tuple(enc["input_ids"][crop:])
            if tail<=crop or ids in scored:continue
            scored.add(ids)
            items.append(dict(id=str(i),cluster=str(i),ids=enc["input_ids"][crop:],tail=tail-crop))
            if len(items)==64:break
        assert len(items)==64
        rev=LAMBADA; excluded=len(old_ids)
    else:
        src=CACHE/"test.parquet"
        lines=pq.read_table(src)["text"].to_pylist()
        titles=[];offset=0
        for line in lines:
            if re.fullmatch(r"\s*=\s+[^=]+?\s+=\s*",line):titles.append((offset,line.strip()))
            offset+=len(line)+2
        enc=tok("\n\n".join(lines),add_special_tokens=False,return_offsets_mapping=True,verbose=False)
        ids=enc["input_ids"];offsets=np.array([s for s,e in enc["offset_mapping"]])
        bounds=np.searchsorted(offsets,[x[0] for x in titles]).tolist()+[len(ids)]
        used=read(ROOT/"olmoe/results/manifest.json")["window_starts"]
        old_titles={i["cluster"] for i in read(V1/"results/wiki_inputs.json")["items"]}
        eligible=[i for i,(s,e) in enumerate(zip(bounds,bounds[1:])) if e-s>=192 and titles[i][1] not in old_titles
                  and all(e<=k or s>=k+128 for k in used)]
        rng=np.random.default_rng(31002)
        for i in sorted(rng.choice(eligible,min(15,len(eligible)),replace=False)):
            s=int(rng.integers(bounds[i],bounds[i+1]-191))
            items.append(dict(id=str(s),cluster=titles[i][1],ids=ids[s:s+192]))
        assert len({r["cluster"] for r in items})==len(items) and all(r["cluster"] not in old_titles for r in items)
        rev=WIKI;excluded=len(titles)-len(eligible)
    return dict(split=split,source_sha256=filehash(src),revision=rev,excluded=excluded,items=items)
def verify_cache(lock):
    for name,h in lock["weight_hashes"].items():
        if filehash(CACHE/name)!=h:raise ValueError(f"Input mismatch: {name}")

def evaluate():
    if not (OUT/"freeze.json").exists():raise RuntimeError("Seal the configuration first")
    lock=freeze()
    verify_cache(lock)
    roles={k:Arm(**v) for k,v in lock["roles"].items()}
    model=seed_model(CACHE)
    for split in ("lambada","wiki"):
        data=fresh(split)
        expected_src=read(V1/("results/"+split+"_inputs.json"))["source_sha256"]
        assert data["source_sha256"]==expected_src
        locked(OUT/(split+"_inputs.json"),data)
        arms=dedup(list(roles.values()))
        # Shift sorting to the batch scheduler only; do not alter token homes within windows.
        items=data["items"]
        for start in range(0,len(items),12):
            run_batch(model,items[start:start+12],arms,OUT/split/f"batch{start//12:02d}")
    locked(OUT/"complete.json",dict(freeze_sha256=filehash(OUT/"freeze.json"),datasets=["lambada","wiki"]))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("freeze","evaluate"))
    s=p.parse_args().stage
    if s=="freeze":freeze()
    else:evaluate()
