"""Evaluate new local JSONL texts through a frozen Phase 8 two-leg communication policy."""
import argparse
import json
import math
import os
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];P8=ROOT/"phase8"
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",required=True,choices=["olmoe","granite"]);ap.add_argument("--texts",required=True,type=Path)
    ap.add_argument("--role",choices=["finalist","ordinary","primary","reference"],default="finalist")
    ap.add_argument("--output",required=True,type=Path);ap.add_argument("--max-tokens",type=int,default=512);ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--cache",type=Path,help="Directory containing the verified BF16 checkpoint and tokenizer")
    a=ap.parse_args()
    if a.max_tokens<2 or a.threads<1:ap.error("Positive threads and at least two input tokens required")
    if a.output.exists():ap.error("Output already exists")
    default="errorledger-olmoe" if a.model=="olmoe" else "rectification-granite-1b"
    cache=(a.cache or Path.home()/"Library/Caches"/default).resolve()
    os.environ["RECT_CACHE"]=str(cache);sys.dont_write_bytecode=True
    sys.path.insert(0,str(P8/"codec"));from live import prior,score
    from tokenizers import Tokenizer
    from phase8_public_ck import verify_cache
    check=verify_cache(ROOT,a.model,cache)
    if a.model=="granite":
        import granite_native
        granite_native.CACHE=cache
    with (P8/"design/selection"/(a.model+".json")).open() as f:role=json.load(f)["roles"][a.role]
    with (P8/"design/methods"/(a.model+".json")).open() as f:table=json.load(f)
    methods={n:table[n] for n in dict.fromkeys(["bf16_grouped",role])}
    tokenizer=Tokenizer.from_file(str(cache/"tokenizer.json"));rows=[];seen=set();net=None
    for line in a.texts.read_text().splitlines():
        d=json.loads(line);key=d["id"];ids=tokenizer.encode(d["text"],add_special_tokens=False).ids[:a.max_tokens]
        if key in seen or len(ids)<2:raise ValueError(f"Duplicated ID or too few tokens: {key}")
        seen.add(key)
        if net is None:net=prior.load(a.model,a.threads)
        by_arm,_,_=score(net,a.model,[dict(id=key,cluster=key,ids=ids)],methods)
        rows.append({n:{k:v for k,v in arows[0].items() if k!="layers"} for n,arows in by_arm.items()})
    if not rows:raise ValueError("Empty corpus")
    n=sum(r[role]["tokens"] for r in rows);nll=sum(r[role]["nll_sum"] for r in rows)/n
    out=dict(model=a.model,role=a.role,method=role,revision=check["revision"],articles=len(rows),targets=n,nll=nll,ppl=math.exp(nll),
             accuracy=sum(r[role]["correct"] for r in rows)/n,
             bytes_per_target=sum(r[role]["dispatch_bytes"]+r[role]["return_bytes"] for r in rows)/n,rows=rows)
    with a.output.open("x") as f:json.dump(out,f,allow_nan=False)
    print(f"{role} | {n} targets | NLL {nll:.6f} | {out['bytes_per_target']:.2f} application bytes/target")
if __name__=="__main__":main()
