"""Seeded disjoint WikiText article allocation and fresh reasoning items."""
import re
import argparse
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from environment4 import ROOT4,P3,V1,RESULT,CACHE4,read,locked,filehash,prior_manifest
from data import WIKI,ARC,fetch

def articles(rows):
    doc={};title=None
    for row in rows:
        if re.fullmatch(r"\s*=\s+[^=]+?\s+=\s*",row):
            title=row.strip();doc.setdefault(title,[])
        elif title and row.strip():doc[title].append(row.strip())
    return {k:"\n\n".join(v) for k,v in doc.items()}

def make_wiki(final=False,n=0):
    src=fetch(CACHE4,"phase4-wiki-train.parquet","Salesforce/wikitext",WIKI,"wikitext-2-raw-v1/train-00000-of-00001.parquet")
    prior=set()
    for fn in ("validation.parquet","test.parquet"):
        prior.update(articles(pq.read_table(CACHE4/fn)["text"].to_pylist()))
    docs=articles(pq.read_table(src)["text"].to_pylist())
    names=sorted(k for k,v in docs.items() if k not in prior and len(v)>=1500)
    rng=np.random.default_rng(41001)
    names=[names[i] for i in rng.permutation(len(names))]
    tok=AutoTokenizer.from_pretrained(CACHE4,local_files_only=True)
    alloc={"fit":(0,48,64),"dev":(48,60,48),"select":(60,84,64)}
    if final:
        if not (RESULT/"freeze.json").exists():raise ValueError("Freeze first")
        alloc={"confirm":(84,84+n,64)}
    for stage,(a,b,width) in alloc.items():
        items=[]
        for j,k in enumerate(names[a:b],a):
            text=docs[k];enc=tok(text,add_special_tokens=False,return_offsets_mapping=True,verbose=False)
            start=int(np.random.default_rng(42000+j).integers(0,len(enc["input_ids"])-width+1))
            left=enc["offset_mapping"][start][0];right=enc["offset_mapping"][start+width-1][1]
            items.append(dict(id=f"wt-train-{j}-{start}",cluster=k,offset=start,ids=enc["input_ids"][start:start+width],text=text[left:right]))
        assert len(items)==b-a
        locked(RESULT/(stage+".json"),dict(split=stage,revision=WIKI,source_sha256=filehash(src),items=items))
        print(stage,len(items),len(items)*width,flush=True)
def arc():
    if not (RESULT/"freeze.json").exists():raise ValueError("Freeze first")
    tok=AutoTokenizer.from_pretrained(CACHE4,local_files_only=True)
    src=CACHE4/"phase3-arc-challenge.parquet"
    assert filehash(src) in read(P3/"results/arc_challenge_inputs.json")["source_sha256"].values()
    rows=pq.read_table(src).to_pylist();used_ids=set();used_seq=set()
    for f in (P3/"results/arc_challenge_inputs.json",V1/"results/arc_inputs.json"):
        for x in read(f)["items"]:used_ids.add(x["id"]);used_seq.add(tuple(x["ids"]))
    items=[]
    for j in np.random.default_rng(41003).permutation(len(rows)):
        row=rows[int(j)];opts=[chr(65+k) for k in range(len(row["choices"]["text"]))]
        prompt="Question: "+row["question"]+"\n"+"\n".join(f"{a}. {s}" for a,s in zip(opts,row["choices"]["text"]))+"\nAnswer:"
        ids=tok(prompt,add_special_tokens=False)["input_ids"]
        if row["id"] in used_ids or tuple(ids) in used_seq:continue
        cont=[tok(prompt+" "+a,add_special_tokens=False)["input_ids"] for a in opts]
        assert all(v[:-1]==ids for v in cont)
        items.append(dict(id=row["id"],cluster=row["id"],ids=ids,text=prompt,choices=[k[-1] for k in cont],label=row["choices"]["label"].index(row["answerKey"])))
        used_ids.add(row["id"]);used_seq.add(tuple(ids))
        if len(items)==192:break
    assert len(items)==192
    locked(RESULT/"arc.json",dict(split="arc",revision=ARC,source_sha256=filehash(src),items=items))
if __name__=="__main__":
    locked(RESULT/"prior.json",prior_manifest());make_wiki()
