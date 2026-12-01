"""Deterministic sampling. New evaluation examples require a verified freeze."""
from pathlib import Path
import hashlib
import json
import re
import requests

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

WIKI="b08601e04326c79dfdd32d625aee71d232d685c3"
LAMBADA="900124bf3b8235c6daf21033af9948b3f07346c4"
ARC="210d026faf9955653af8916fad021475a3f00453"


def fetch(root,name,repo,rev,path):
    dest=root/name
    if not dest.exists():
        r=requests.get(f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}",timeout=90)
        r.raise_for_status()
        tmp=dest.with_suffix(".part");tmp.write_bytes(r.content);tmp.replace(dest)
    return dest


def filehash(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def sample(cache,split,pilot):
    tok=AutoTokenizer.from_pretrained(cache,local_files_only=True)
    if split in ("dev","wiki"):
        if split=="dev":
            src=fetch(cache,"validation.parquet","Salesforce/wikitext",WIKI,"wikitext-2-raw-v1/validation-00000-of-00001.parquet")
        else:src=cache/"test.parquet"
        rows=pq.read_table(src)["text"].to_pylist()
        text="\n\n".join(rows)
        enc=tok(text,add_special_tokens=False,return_offsets_mapping=split=="wiki",verbose=False)
        ids=enc["input_ids"]
        if split=="dev":
            rng=np.random.default_rng(601);edges=np.linspace(0,len(ids)//96,13,dtype=int)
            starts=[96*int(rng.integers(a,b)) for a,b in zip(edges[:-1],edges[1:])]
            items=[dict(id=str(s),cluster=str(s),ids=ids[s:s+96]) for s in starts]
        else:
            rng=np.random.default_rng(1601)
            titles=[];offset=0
            for line in rows:
                if re.fullmatch(r"\s*=\s+[^=]+?\s+=\s*",line):
                    titles.append((offset,line.strip()))
                offset+=len(line)+2
            char_starts=np.array([x[0] for x in enc["offset_mapping"]])
            boundaries=np.searchsorted(char_starts,[k for k,_ in titles]).tolist()+[len(ids)]
            orig=json.loads((pilot/"manifest.json").read_text())
            pilot_ids=np.load(pilot/"input_ids.npy")
            excluded=set()
            for i,s in enumerate(orig["window_starts"]):
                assert ids[s:s+128]==pilot_ids[i].tolist()
                for j,(a,b) in enumerate(zip(boundaries,boundaries[1:])):
                    if s<b and s+128>a:excluded.add(j)
            eligible=[j for j,(a,b) in enumerate(zip(boundaries,boundaries[1:])) if j not in excluded and b-a>=256]
            chosen=rng.choice(eligible,min(32,len(eligible)),replace=False)
            items=[]
            for j in sorted(chosen):
                a,b=boundaries[j:j+2]
                for index in sorted(rng.choice((b-a)//128,2,replace=False)):
                    s=int(a+128*index)
                    items.append(dict(id=str(s),cluster=titles[j][1],ids=ids[s:s+128]))
        rev=WIKI
    elif split=="lambada":
        src=fetch(cache,"rect-lambada-en.parquet","EleutherAI/lambada_openai",LAMBADA,"en/test/en.parquet")
        data=pq.read_table(src).to_pylist()
        items=[]
        for i in np.random.default_rng(1602).choice(len(data),48,replace=False):
            text=data[i]["text"].rstrip()
            match=re.search(r"\S+$",text);assert match
            enc=tok(text,add_special_tokens=False,return_offsets_mapping=True)
            start=next(k for k,(_,end) in enumerate(enc["offset_mapping"]) if end>match.start())
            crop=max(0,len(enc["input_ids"])-128)
            assert start>crop
            items.append(dict(id=str(i),cluster=str(i),ids=enc["input_ids"][crop:],tail=start-crop))
        rev=LAMBADA
    elif split=="arc":
        src=fetch(cache,"rect-arc-easy.parquet","allenai/ai2_arc",ARC,"ARC-Easy/test-00000-of-00001.parquet")
        data=pq.read_table(src).to_pylist();items=[]
        for i in np.random.default_rng(1603).choice(len(data),96,replace=False):
            row=data[i]; texts=row["choices"]["text"];labels=row["choices"]["label"]
            options=[chr(65+j) for j in range(len(texts))]
            prompt="Question: "+row["question"]+"\n"+"\n".join(f"{a}. {b}" for a,b in zip(options,texts))+"\nAnswer:"
            ids=tok(prompt,add_special_tokens=False)["input_ids"]
            continuations=[tok(prompt+" "+a,add_special_tokens=False)["input_ids"] for a in options]
            assert all(c[:-1]==ids for c in continuations)
            items.append(dict(id=row["id"],cluster=row["id"],ids=ids,choices=[c[-1] for c in continuations],
                              label=labels.index(row["answerKey"])))
        rev=ARC
    else:raise ValueError(split)
    return dict(split=split,revision=rev,source_sha256=filehash(src),items=items)
