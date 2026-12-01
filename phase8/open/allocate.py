"""Portable replay of the frozen article allocator using a digest-only historical exclusion index."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pyarrow
import requests

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
D=ROOT/"phase8/design"
sys.path.insert(0,str(D))
import panels
from io8 import lock, read, sha

prior=panels.prior
CACHE=Path.home()/"Library/Caches"
INDEX=HERE/"historical_exclusions.bin"
DESCRIPTION=HERE/"historical_exclusions.json"
GROUPS=("confirmation","robust512","robust2048")
MAGIC=b"RECTIDX1"
WORD=32


def title_digest(s):
    return hashlib.sha256(prior.name(s).encode("utf-8")).digest()


def span_digests(ids):
    ary=np.asarray(ids,dtype="<u4")
    if len(ary)<32:return set()
    return {hashlib.sha256(window).digest() for window in np.lib.stride_tricks.sliding_window_view(ary,32)}


def build_index():
    # The recorded historical source hashes are independent of new model outcomes.
    audit=read(D/"input_audit.json");sources=audit["source_hashes"]
    titles=set();spans=set();count=0
    for k,expected in sources.items():
        path=ROOT/k
        if sha(path)!=expected:raise ValueError(f"Historical input hash mismatch: {k}")
        if path.suffix==".npy":rows=({"ids":v} for v in np.load(path,allow_pickle=False))
        else:rows=read(path)["items"]
        for row in rows:
            count+=1
            if "cluster" in row:titles.add(title_digest(row["cluster"]))
            spans.update(span_digests(row.get("ids",())))
    assert count==audit["historical_scanned_rows"] and len(titles)==audit["historical_unique_titles"]
    expected=read(D/"confirmation.json")["meta"]["sources"]
    if list(sources)!=list(expected)[:len(sources)] or any(expected[k]!=v for k,v in sources.items()):
        raise ValueError("Historical source identity differs from the preregistered panel")
    with tempfile.NamedTemporaryFile(dir=HERE,delete=False) as f:
        temp=Path(f.name)
        f.write(MAGIC+struct.pack("<QQ",len(titles),len(spans)))
        for values in (titles,spans):
            for h in sorted(values):f.write(h)
    try:
        digest=sha(temp)
        if INDEX.exists():
            if sha(INDEX)!=digest:raise ValueError("Existing rejection index differs")
        else:temp.replace(INDEX)
    finally:temp.unlink(missing_ok=True)
    data=dict(format="RECTIDX1: magic, little-endian uint64 title and span counts, sorted raw SHA-256 title digests, then sorted raw SHA-256 span digests",
        title_encoding="UTF-8 of registered NFKC/casefold title normalizer",
        span_encoding="32 contiguous OLMoE token IDs, little-endian uint32",
        historical_rows=count,titles=len(titles),spans=len(spans),source_hashes=sources,sha256=digest)
    lock(DESCRIPTION,data)
    print(count,"historical rows,",len(titles),"distinct titles,",len(spans),"distinct 32-token spans",flush=True)


class HashedTitles:
    def __init__(self,digests):self.digests=set(digests)
    def __contains__(self,k):return title_digest(k) in self.digests
    def update(self,keys):self.digests.update(title_digest(k) for k in keys)
    def add(self,k):self.digests.add(title_digest(k))


def exclusions():
    meta=read(DESCRIPTION)
    if sha(INDEX)!=meta["sha256"]:raise ValueError("Historical exclusion index hash mismatch")
    audit=read(D/"input_audit.json")
    if meta["source_hashes"]!=audit["source_hashes"] or meta["historical_rows"]!=audit["historical_scanned_rows"]:
        raise ValueError("Historical source binding differs from the recorded audit")
    with INDEX.open("rb") as f:
        if f.read(8)!=MAGIC:raise ValueError("Wrong index header")
        nt,ns=struct.unpack("<QQ",f.read(16))
        if (nt,ns)!=(meta["titles"],meta["spans"]):raise ValueError("Index counts")
        def index_records(n):
            data=f.read(n*WORD)
            if len(data)!=n*WORD:raise ValueError("Truncated digest array")
            return {data[i:i+WORD] for i in range(0,len(data),WORD)}
        titles=HashedTitles(index_records(nt));spans=index_records(ns)
        if len(titles.digests)!=nt or len(spans)!=ns or f.read(1):raise ValueError("Invalid digest records")
    return spans,titles,dict(meta["source_hashes"])


def inputs(cache):
    meta=read(D/"confirmation.json")["meta"];revision=meta["revision"]
    base=f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{revision}"
    files=[]
    for local,split in (("phase4-wiki-train.parquet","train"),("validation.parquet","validation"),("test.parquet","test")):
        end=f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet"
        files.append((cache/"errorledger-olmoe"/local,base+"/"+end,meta["sources"][local]))
    for i,digest in enumerate(meta["shards"]):
        name=f"train-{i:05}-of-{len(meta['shards']):05}.parquet"
        files.append((cache/"rectification-phase7"/name,base+"/wikitext-103-raw-v1/"+name,digest))
    models=read(D/"checkpoints.json")
    for m,c,repo in (("olmoe","errorledger-olmoe","allenai/OLMoE-1B-7B-0125"),
                      ("granite","rectification-granite-1b","ibm-granite/granite-3.0-1b-a400m-base")):
        url=f"https://huggingface.co/{repo}/resolve/{models[m]['revision']}/tokenizer.json"
        files.append((cache/c/"tokenizer.json",url,meta["tokenizer_hashes"][m]))
    return files


def fetch(cache):
    for path,url,expected in inputs(cache):
        if path.exists():
            if sha(path)!=expected:raise ValueError(f"Existing allocator input differs: {path}")
            continue
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            out=Path(temp)/"download"
            with requests.get(url,stream=True,timeout=(20,180)) as resp:
                resp.raise_for_status()
                with out.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1<<20):f.write(chunk)
            if sha(out)!=expected:raise ValueError(f"Download hash mismatch: {url}")
            out.replace(path)
        print("Verified",path.name,flush=True)
    print("All five WikiText Parquets and both tokenizer files match the locked hashes.")


def replay(cache,out):
    for path,_,expected in inputs(cache):
        if not path.is_file() or sha(path)!=expected:raise ValueError(f"Prepare pinned input with the fetch command: {path}")
    with tempfile.TemporaryDirectory(prefix="rect8-allocator-shadow-") as temp:
        # Do not read any historical articles from the extracted tree or from a full checkout.
        # All original Phase 7 panel contributions were folded into the static index, once.
        shadow=Path(temp)
        with (patch.object(panels,"ROOT",shadow),patch.object(panels,"HOME8",out),
              patch.object(panels,"CACHE",cache),patch.object(prior,"CACHE",cache),
              patch.object(prior,"history",exclusions),patch.object(prior,"spans",span_digests)):
            panels.allocate()
    results={}
    for name in GROUPS:
        generated=out/"design"/(name+".json");source=D/(name+".json")
        if sha(generated)!=sha(source):raise ValueError(f"{name} replay differs from frozen bytes")
        results[name]=sha(generated)
    print("All panel files reproduced byte-for-byte, including article contents, order, and source metadata:",results,flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action",choices=("build-index","fetch","replay"))
    ap.add_argument("--cache",type=Path,default=CACHE)
    ap.add_argument("--output",type=Path,help="Optional new or matching external directory to retain replayed panels")
    a=ap.parse_args()
    pyarrow.set_cpu_count(1);pyarrow.set_io_thread_count(1)
    if a.action=="build-index":build_index()
    elif a.action=="fetch":fetch(a.cache)
    elif a.output:
        out=a.output.resolve()
        if out==ROOT or ROOT in out.parents:raise ValueError("Choose an output directory outside the repository")
        replay(a.cache,out)
    else:
        with tempfile.TemporaryDirectory(prefix="rect8-allocator-output-") as tmp:replay(a.cache,Path(tmp))


if __name__=="__main__":main()
