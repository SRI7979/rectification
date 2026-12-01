"""Prospective title and token-span allocation using only pinned on-disk open source data."""
import hashlib
import sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from io8 import ROOT,HOME8,lock,read,sha

sys.path.insert(0,str(ROOT/"phase7/design"))
import sample as prior
SEED=812881
CACHE=Path.home()/"Library/Caches"
def allocate():
    banned,titles,files=prior.history()
    for f in sorted((ROOT/"phase7/design").glob("panel*.json")):
        files[str(f.relative_to(ROOT))]=sha(f)
        for d in read(f)["items"]:
            titles.add(prior.name(d["cluster"]));banned.update(prior.spans(d["ids"]))
    for fname in ("phase4-wiki-train.parquet","validation.parquet","test.parquet"):
        f=CACHE/"errorledger-olmoe"/fname
        titles.update(prior.texts([f]));files[fname]=sha(f)
    docs=prior.texts(prior.corpus(False))
    pool=sorted(k for k,v in docs.items() if len(v)>=1500 and k not in titles)
    ot=Tokenizer.from_file(str(CACHE/"errorledger-olmoe/tokenizer.json"))
    gt=Tokenizer.from_file(str(CACHE/"rectification-granite-1b/tokenizer.json"))
    order=np.random.default_rng(SEED).permutation(len(pool))
    checks={"too_short":0,"token_boundary":0,"duplicate_span":0,"granite_length":0}
    groups={"robust2048":(2048,2),"robust512":(512,4),"confirmation":(64,2048)}
    result={k:[] for k in groups}
    for index in order:
        group=next((k for k,(w,n) in groups.items() if len(result[k])<n),None)
        if group is None:break
        width=groups[group][0];title=pool[int(index)];doc=docs[title]
        enc=ot.encode(doc,add_special_tokens=False);allids=enc.ids
        if len(allids)<width:checks["too_short"]+=1;continue
        salt=int.from_bytes(hashlib.sha256(f"{SEED}:{title}:{width}".encode()).digest()[:8],"little")
        off=int(np.random.default_rng(salt).integers(len(allids)-width+1));ids=allids[off:off+width]
        a,b=enc.offsets[off][0],enc.offsets[off+width-1][1];excerpt=doc[a:b]
        if ot.encode(excerpt,add_special_tokens=False).ids!=ids or ot.decode(ids,skip_special_tokens=False)!=excerpt:
            checks["token_boundary"]+=1;continue
        spans=prior.spans(ids)
        if spans & banned:checks["duplicate_span"]+=1;continue
        gi=gt.encode(excerpt,add_special_tokens=False).ids
        if len(gi)<(2 if width==64 else width):checks["granite_length"]+=1;continue
        row=dict(id=f"p8-{index}-{off}",cluster=title,text=excerpt,offset=off,ids=ids,
                 granite_ids=gi if width==64 else gi[:width],granite_excerpt_tokens=len(gi))
        result[group].append(row);banned.update(spans)
    assert all(len(result[k])==v[1] for k,v in groups.items())
    assert len({d["cluster"] for ds in result.values() for d in ds})==sum(n for _,n in groups.values())
    meta=dict(seed=SEED,sources=files,shards=prior.SHARDS,revision=prior.SOURCE_REV,eligible=len(pool),exclusions=checks,
              tokenizer_hashes={m:sha(CACHE/c/"tokenizer.json") for m,c in (("olmoe","errorledger-olmoe"),("granite","rectification-granite-1b"))})
    for name,items in result.items():lock(HOME8/"design"/(name+".json"),dict(meta=meta,items=items))
    print({k:len(v) for k,v in result.items()},checks)
if __name__=="__main__":allocate()
