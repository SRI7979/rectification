"""Check frozen OLMoE windows for identical contiguous token spans in prior project inputs."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def spans(ids,length):
    ary=np.asarray(ids,dtype="<u4")
    if len(ary)>=length:
        yield from (a.tobytes() for a in np.lib.stride_tricks.sliding_window_view(ary,length))

def main():
    manifest=HERE/"results/olmoe/confirmation_inputs.json"
    fresh=json.loads(manifest.read_text())["items"]
    targets=(32,64)
    fresh_spans={k:defaultdict(set) for k in targets}
    for row in fresh:
        for k,d in fresh_spans.items():
            for seq in spans(row["ids"],k):
                d[seq].add(row["id"])
    repeats={k:sorted({name for names in lookup.values() if len(names)>1 for name in names})
             for k,lookup in fresh_spans.items()}
    files=[ROOT/"olmoe/results/input_ids.npy",*sorted((ROOT/"rectification_v1/results").glob("*_inputs.json")),
           *sorted((ROOT/"phase3/results").glob("*_inputs.json")),
           *(ROOT/"phase4/results"/(n+".json") for n in ("fit","dev","select","confirm","arc")),
           ROOT/"phase5/inputs/validation.json"]
    history={}
    for p in files:
        if p.suffix==".npy":
            ids=np.load(p,allow_pickle=False)
        else:
            ids=[x["ids"] for x in json.loads(p.read_text())["items"]]
        matches={}
        for k,lookup in fresh_spans.items():
            matches[k]=sorted({name for row in ids for sub in spans(row,k) for name in lookup.get(sub,())})
        history[str(p.relative_to(ROOT))]=dict(sha256=digest(p),windows=len(ids),fresh_ids_sharing_a_contiguous_span=matches)
    result=dict(fresh_manifest=digest(manifest),fresh_windows=len(fresh),fresh_window_tokens=64,span_lengths=list(targets),
                paired_fresh_ids_within_panel=repeats,historical_inputs=history,
                scope="Exact OLMoE token strings in archived project windows. Granite uses the same source text. This audit does not estimate checkpoint pretraining overlap.")
    out=HERE/"results/overlap_audit.json"
    saved=json.dumps(result,indent=2)+"\n"
    if out.exists() and out.read_text()!=saved:raise ValueError("Different existing overlap audit")
    out.write_text(saved)
    counts={k:len({a for record in history.values() for a in record["fresh_ids_sharing_a_contiguous_span"][k]}) for k in targets}
    print(len(fresh),"fresh windows;",sum(record["windows"] for record in history.values()),"historical windows;",counts,"fresh hits")

if __name__=="__main__":main()
