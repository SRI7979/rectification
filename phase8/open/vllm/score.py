"""Score token-ID prompts against the local vLLM completions endpoint."""
import argparse
import json
import math
from pathlib import Path
import urllib.request
def metric(ids,result):
    choices=result["choices"]
    if len(choices)!=1 or choices[0].get("prompt_token_ids")!=ids:
        raise ValueError("Server token IDs differ from supplied prompt")
    series=choices[0]["prompt_logprobs"]
    if len(series)!=len(ids) or series[0] is not None:raise ValueError("Prompt tokenization changed")
    chosen=[one[str(token)] for one,token in zip(series[1:],ids[1:])]
    vals=[-float(o["logprob"]) for o in chosen]
    if any(not math.isfinite(x) or x<0 for x in vals):raise ValueError("Invalid target log probability")
    if any(type(o["rank"]) is not int or o["rank"]<1 for o in chosen):raise ValueError("Missing or invalid target rank")
    return dict(targets=len(vals),nll_sum=math.fsum(vals),correct=sum(o["rank"]==1 for o in chosen))
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--docs",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--key",choices=["ids","granite_ids"],default="ids");ap.add_argument("--port",type=int,default=8000)
    ap.add_argument("--served-model",default="rectification-eval");a=ap.parse_args()
    docs=json.loads(a.docs.read_text())["items"]
    if not docs or len({d["id"] for d in docs})!=len(docs):raise ValueError("Unique nonempty document IDs required")
    rows=[]
    for d in docs:
        ids=d[a.key]
        if len(ids)<2:raise ValueError("At least two tokens required")
        req=dict(model=a.served_model,prompt=ids,prompt_logprobs=1,return_token_ids=True,max_tokens=1,temperature=0,add_special_tokens=False,stream=False)
        http=urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/completions",json.dumps(req).encode(),headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(http,timeout=900) as resp:data=json.load(resp)
        rows.append(dict(id=d["id"],**metric(ids,data)))
    n=sum(r["targets"] for r in rows);nll=sum(r["nll_sum"] for r in rows)/n
    with a.output.open("x") as f:json.dump(dict(mode="vLLM quality simulation",model=a.served_model,rows=rows,targets=n,nll=nll,ppl=math.exp(nll),accuracy=sum(r["correct"] for r in rows)/n),f)
if __name__=="__main__":main()
