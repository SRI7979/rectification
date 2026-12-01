"""Independent disjointness and tokenizer checks; reads no scores or weights."""
from collections import defaultdict
from pathlib import Path
import sys
import unicodedata
import hashlib
import json
import numpy as np
from tokenizers import Tokenizer
from io8 import ROOT,HOME8,read,sha,lock
D=HOME8/"design"
def title(s):return " ".join(unicodedata.normalize("NFKC",s).strip().strip("=").casefold().split())
def pieces(ids):
    # Store hashes of 32 consecutive native OLMoE IDs in little-endian form.
    a=np.asarray(ids,dtype="<u4")
    for i in range(len(a)-31):yield hashlib.blake2b(a[i:i+32].tobytes(),digest_size=16).digest()
def main():
    panels={k:read(D/(k+".json"))["items"] for k in ("confirmation","robust512","robust2048")}
    seen_titles=set();new={};old_titles=set();cnt=0
    cache=Path.home()/"Library/Caches"
    ot=Tokenizer.from_file(str(cache/"errorledger-olmoe/tokenizer.json"))
    gt=Tokenizer.from_file(str(cache/"rectification-granite-1b/tokenizer.json"))
    for name,rows in panels.items():
        for d in rows:
            key=title(d["cluster"]);assert key not in seen_titles;seen_titles.add(key)
            assert ot.encode(d["text"],add_special_tokens=False).ids==d["ids"]
            g=gt.encode(d["text"],add_special_tokens=False).ids
            assert d["granite_ids"]==(g if name=="confirmation" else g[:len(d["ids"])])
            local=set(pieces(d["ids"]));assert not new.keys()&local
            new.update(dict.fromkeys(local,d["id"]))
    p6=read(ROOT/"phase6/quality/results/overlap_audit.json")
    source=list(p6["historical_inputs"])+["phase6/quality/results/olmoe/confirmation_inputs.json","phase6/nvidia/workloads.json"]
    source.extend(str(f.relative_to(ROOT)) for f in sorted((ROOT/"phase7/design").glob("panel*.json")))
    for k in source:
        f=ROOT/k
        if f.suffix==".npy":old=[dict(ids=x) for x in np.load(f,allow_pickle=False)]
        else:old=read(f)["items"]
        for d in old:
            cnt+=1
            if "cluster" in d:old_titles.add(title(d["cluster"]))
            if any(h in new for h in pieces(d.get("ids",[]))):raise ValueError(k)
    assert not old_titles&seen_titles
    for model,n in [("olmoe",1536),("granite",2048)]:
        assert read(D/"inputs"/(model+"-confirm.json"))["items"]==panels["confirmation"][:n]
    code=read(D/"code.json")["items"]
    for d in code:
        assert ot.encode(d["text"],add_special_tokens=False).ids==d["ids"]
        assert gt.encode(d["text"],add_special_tokens=False).ids==d["granite_ids"]
        assert not any(h in new for h in pieces(d["ids"]))
    assert len(code)==len({d["cluster"] for d in code})==12
    assert read(D/"inputs/robust.json")["items"]==panels["robust512"]+panels["robust2048"]+code
    lock(D/"input_audit.json",dict(tokenization_checked=len(seen_titles)+len(code),fresh_wiki_titles=len(seen_titles),
         unique_32_token_spans=len(new),historical_scanned_rows=cnt,historical_unique_titles=len(old_titles),
         overlap_wiki_titles=0,overlap_native_32_spans=0,source_hashes={k:sha(ROOT/k) for k in source}))
if __name__=="__main__":main()
