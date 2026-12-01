"""Select three disjoint fresh article panels without loading any model or reading new outcomes."""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import subprocess
import unicodedata

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from common import CACHE, HERE, ROOT, SHARDS, SOURCE_REV, locked, read, sha

TITLE = re.compile(r"\s*=\s+[^=]+?\s+=\s*")
DESTINATIONS = ("panel.json", "panel_deepseek.json", "panel_wp4.json")
SEED = 710063
WIDTH = 64
SPAN = 32


def name(s):
    return " ".join(unicodedata.normalize("NFKC", s.strip().strip("=").strip()).casefold().split())


def texts(paths):
    doc=defaultdict(list);title=None
    for p in paths:
        for block in pq.ParquetFile(p).iter_batches(batch_size=8192,columns=["text"]):
            for line in block.column(0).to_pylist():
                if TITLE.fullmatch(line):title=name(line)
                elif title and line.strip():doc[title].append(line.strip())
    return {k:"\n\n".join(lines) for k,lines in doc.items()}


def corpus(fetch):
    base=CACHE/"rectification-phase7";base.mkdir(exist_ok=True)
    paths=[]
    for i,digest in enumerate(SHARDS):
        fn=f"train-{i:05d}-of-00002.parquet";p=base/fn
        if not p.exists() and fetch:
            part=p.with_suffix(".part")
            subprocess.run(["curl","--fail","--location","--retry","2","--silent","--show-error",
                            f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{SOURCE_REV}/wikitext-103-raw-v1/{fn}","--output",str(part)],check=True)
            assert sha(part)==digest
            part.replace(p)
        if not p.is_file() or sha(p)!=digest:raise RuntimeError(f"Missing or invalid pinned shard {fn}. Run sample.py --fetch")
        paths.append(p)
    return paths


def spans(seq):
    ary=np.asarray(seq,dtype="<u4")
    return {a.tobytes() for a in np.lib.stride_tricks.sliding_window_view(ary,SPAN)} if len(ary)>=SPAN else set()


def history():
    manifest=read(ROOT/"phase6/quality/results/overlap_audit.json")
    files=[ROOT/p for p in manifest["historical_inputs"]]+[ROOT/"phase6/quality/results/olmoe/confirmation_inputs.json",
                                                          ROOT/"phase6/nvidia/workloads.json"]
    tokens=set(); titles=set();digests={}
    for p in files:
        digests[str(p.relative_to(ROOT))]=sha(p)
        if p.suffix==".npy":
            for row in np.load(p,allow_pickle=False):tokens.update(spans(row))
        else:
            for d in read(p)["items"]:
                if "ids" in d:tokens.update(spans(d["ids"]))
                if "cluster" in d:titles.add(name(d["cluster"]))
    return tokens,titles,digests


def build(fetch=False):
    paths=corpus(fetch)
    ol=CACHE/"errorledger-olmoe";gr=CACHE/"rectification-granite-1b"
    excluded,titles,sources=history()
    wiki2_files=[ol/f for f in ("phase4-wiki-train.parquet","validation.parquet","test.parquet")]
    for p in wiki2_files:titles.update(texts([p]))
    docs=texts(paths);pool=sorted(k for k,v in docs.items() if len(v)>=1500 and k not in titles)
    # Per-title streams keep the offset fixed if a previous candidate is excluded.
    rng=np.random.default_rng(SEED);order=rng.permutation(len(pool))
    max_n=max(read(HERE/"power.json")["rate_n"].values())
    if len(pool)<max_n*len(DESTINATIONS):raise RuntimeError(f"Eligible titles {len(pool)} below required panel capacity")
    ot=AutoTokenizer.from_pretrained(ol,local_files_only=True);gt=AutoTokenizer.from_pretrained(gr,local_files_only=True)
    meta=dict(corpus="Salesforce/wikitext wikitext-103-raw-v1 train",revision=SOURCE_REV,shards=SHARDS,
              wiki2_file_sha256={p.name:sha(p) for p in wiki2_files},
              tokenizer_sha256={m:sha(c/"tokenizer.json") for m,c in (("olmoe",ol),("granite",gr))},
              prior_inputs=sources,excluded_title_count=len(titles),eligible_title_count=len(pool),
              span_tokens=SPAN,prior_token_spans=len(excluded),seed=SEED)
    panels=[[] for _ in DESTINATIONS];accepted=0;rejected=0
    for index in order:
        k=pool[int(index)];text=docs[k]
        group=accepted%len(panels)
        enc=ot(text,return_offsets_mapping=True,add_special_tokens=False,verbose=False)
        ids=enc["input_ids"]
        if len(ids)<WIDTH:continue
        h=hashlib.sha256(f"{SEED}:{k}".encode()).digest()
        offset=int(np.random.default_rng(int.from_bytes(h[:8],"little")).integers(len(ids)-WIDTH+1))
        seq=ids[offset:offset+WIDTH]
        a,b=enc["offset_mapping"][offset][0],enc["offset_mapping"][offset+WIDTH-1][1]
        excerpt=text[a:b]
        gi=gt(excerpt,add_special_tokens=False,verbose=False)["input_ids"]
        overlap=spans(seq)
        if len(gi)<2 or excluded.intersection(overlap):rejected+=1;continue
        excluded.update(overlap)
        panels[group].append(dict(id=f"p7-{group}-{int(index)}-{offset}",cluster=k,text=excerpt,ids=seq,granite_ids=gi,offset=offset))
        accepted+=1
        if accepted==max_n*len(panels):break
    assert all(len(d)==max_n for d in panels) and len({d["cluster"] for ds in panels for d in ds})==accepted
    meta.update(article_counts=[len(d) for d in panels],selected_targets_olmoe=max_n*(WIDTH-1),
                rejected_inputs_too_short_or_overlapping=rejected,sampling_implementation=sha(__file__))
    for f,items in zip(DESTINATIONS,panels):locked(HERE/f,dict(meta=meta,items=items))
    print(f"{accepted} disjoint fresh articles, {len(pool)} eligible titles, {rejected} lexical exclusions",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--fetch",action="store_true")
    build(ap.parse_args().fetch)
