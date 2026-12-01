"""Frozen secondary transfer to PG-19 books and ARC-Challenge questions."""
from collections import defaultdict
import argparse
import re
from pathlib import Path
import hashlib
import requests
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer
from common import HERE,V1,OUT,CACHE,locked,filehash,read,seed_model
from confirm import freeze,verify_cache
from codec import Arm
from live import run_batch
from analysis import write
from data import fetch,ARC

PG="4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b"
ROLE_NAMES=("native","grouped","v1_cr","2_proposed","2_matched","2_compact_echo","3_proposed","3_matched")
def sample(split):
    if not (OUT/"freeze.json").exists():raise ValueError("Confirmation requires sealed development")
    tok=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)
    items=[];sources={}
    if split=="pg19":
        index=fetch(CACHE,"phase3-pg19-list.txt","deepmind/pg19",PG,"data/test_files.txt")
        entries=sorted(index.read_text().splitlines());sources[index.name]=filehash(index)
        assert len(set(entries))==len(entries)==100
        assert sources[index.name]=="c84c08139695f3312df83239a1a41e7b9cde1baf7c08bfcf230ae09eaaf18d8c"
        rng=np.random.default_rng(31004)
        for j in rng.permutation(len(entries)):
            key=entries[j].strip()
            if not re.fullmatch(r"test/[0-9]+\.txt",key):raise ValueError(key)
            p=CACHE/("phase3-pg19-"+Path(key).name)
            if not p.exists():
                r=requests.get("https://storage.googleapis.com/deepmind-gutenberg/"+key,timeout=60)
                r.raise_for_status()
                tmp=p.with_suffix(".tmp");tmp.write_bytes(r.content);tmp.replace(p)
            ids=tok(p.read_text(),add_special_tokens=False,verbose=False)["input_ids"]
            if len(ids)<256:continue
            s=int(rng.integers(0,len(ids)-255));sources[key]=filehash(p)
            items.append(dict(id=key,cluster=key,ids=ids[s:s+256],offset=s))
            if len(items)==12:break
        rev=PG
    elif split=="arc_challenge":
        src=fetch(CACHE,"phase3-arc-challenge.parquet","allenai/ai2_arc",ARC,"ARC-Challenge/test-00000-of-00001.parquet")
        rows=pq.read_table(src).to_pylist();sources[src.name]=filehash(src)
        previous=read(V1/"results/arc_inputs.json")["items"]
        seen={x["id"] for x in previous};prompts={tuple(x["ids"]) for x in previous}
        for j in np.random.default_rng(31005).permutation(len(rows)):
            row=rows[int(j)]
            if row["id"] in seen:continue
            texts=row["choices"]["text"];labels=row["choices"]["label"]
            opts=[chr(65+i) for i in range(len(texts))]
            prompt="Question: "+row["question"]+"\n"+"\n".join(f"{l}. {s}" for l,s in zip(opts,texts))+"\nAnswer:"
            ids=tok(prompt,add_special_tokens=False)["input_ids"]
            if tuple(ids) in prompts:continue
            prompts.add(tuple(ids))
            tails=[tok(prompt+" "+l,add_special_tokens=False)["input_ids"] for l in opts]
            assert all(t[:-1]==ids for t in tails)
            items.append(dict(id=row["id"],cluster=row["id"],ids=ids,choices=[t[-1] for t in tails],label=labels.index(row["answerKey"])))
            seen.add(row["id"])
            if len(items)==48:break
        rev=ARC
    else:raise ValueError(split)
    assert len({i["id"] for i in items})==len(items)==(12 if split=="pg19" else 48)
    return dict(split=split,revision=rev,source_sha256=sources,items=items)
def execute():
    if not (OUT/"freeze.json").exists():raise ValueError("Freeze first")
    lock=freeze();verify_cache(lock);model=seed_model(CACHE)
    arms=list(dict.fromkeys(Arm(**lock["roles"][k]) for k in ROLE_NAMES))
    for split in ("pg19","arc_challenge"):
        data=sample(split);locked(OUT/(split+"_inputs.json"),data);items=data["items"]
        for start in range(0,len(items),12):
            run_batch(model,items[start:start+12],arms,OUT/split/f"batch{start//12:02d}")
    locked(OUT/"extra_complete.json",dict(freeze_sha256=filehash(OUT/"freeze.json")))
def analyze():
    assert read(OUT/"extra_complete.json")["freeze_sha256"]==filehash(OUT/"freeze.json")
    roles={k:Arm(**read(OUT/"freeze.json")["roles"][k]) for k in ROLE_NAMES}
    rows=[];paired=[]
    for split in ("pg19","arc_challenge"):
        metrics={};rep={}
        expected=read(OUT/(split+"_inputs.json"))["items"]
        draws=np.random.default_rng(31003).integers(len(expected),size=(12000,len(expected)))
        for name,a in roles.items():
            by={}
            for p in sorted((OUT/split).glob("batch*/"+a.key+".json")):
                for x in read(p)["items"]:
                    assert x["id"] not in by
                    l=x.get("layers",{})
                    by[x["id"]]=[x["tokens"],x["nll_sum"],x["correct"],x["logit_sse"],x["n_logits"],x["route_changed"],
                                x["route_total"],sum(l.get("encoded_bytes",[])),x.get("task_correct",0),x.get("task_nll",0),1]
            assert set(by)=={i["id"] for i in expected}
            arr=np.array([by[i["id"]] for i in expected])
            def compute(t):
                n,loss,ok,sse,nel,chg,rt,wire,correct,option_nll,items=t.T
                out=dict(nll=loss/n,ppl=np.exp(loss/n),accuracy=ok/n,rmse=np.sqrt(sse/nel),route_change=chg/rt,
                         return_kib_target=wire/(1024*n))
                if a.method=="native":out.pop("return_kib_target")
                if split=="arc_challenge":out.update(task_accuracy=correct/items,choice_nll=option_nll/items)
                return out
            metrics[name]=compute(arr.sum(0));rep[name]=compute(arr[draws].sum(1))
            for metric,value in metrics[name].items():
                ci=np.quantile(rep[name][metric],[.025,.975])
                rows.append(dict(split=split,role=name,items=len(arr),targets=int(arr[:,0].sum()),
                                 metric=metric,value=value,lo95=ci[0],hi95=ci[1]))
        for lhs,rhs in [("2_proposed","2_matched"),("2_proposed","2_compact_echo"),("2_proposed","v1_cr"),("3_proposed","native"),("3_proposed","3_matched")]:
            for k in metrics[lhs]:
                if k not in metrics[rhs]:continue
                lo,hi=np.quantile(rep[lhs][k]-rep[rhs][k],[.025,.975])
                paired.append(dict(split=split,lhs=lhs,rhs=rhs,metric=k,delta=metrics[lhs][k]-metrics[rhs][k],lo95=lo,hi95=hi))
    write(OUT/"extra.csv",rows);write(OUT/"extra_paired.csv",paired)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["evaluate","analyze"])
    if p.parse_args().stage=="evaluate":execute()
    else:analyze()
