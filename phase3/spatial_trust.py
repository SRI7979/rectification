"""Follow-up to the development oracle overshoot. Restrict flipped coordinates per message."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import torch
from spatial_oracle import HERE,ROOT,load_model,capture,hidden,suffix,packet_levels,nll,levels_metrics,gradient_flip


def select(step, grad, rows, count):
    score = step * grad.flatten(0,1)[rows]
    choice = score.topk(count,largest=False,dim=-1)
    return torch.zeros_like(score,dtype=torch.bool).scatter_(-1,choice.indices,choice.values<0)


def run_candidates(model,data,i,candidates,p,log_teacher,records):
    # Same length and no KV cache. Tile entire causal masks only if the prefix
    # generated a mask per batch row. Check a paired lane against standalone.
    names=list(candidates)
    batch=len(data["ids"])
    for start in range(0,len(names),5):
        subset=names[start:start+5]
        lanes=["nearest"]+subset
        h=torch.cat([hidden(data,i,candidates[k][0]) for k in lanes])
        kwargs=dict(data["kwargs"][i+1])
        mask=kwargs.get("attention_mask")
        if mask is not None and mask.shape[0]==batch:
            kwargs["attention_mask"]=mask.repeat((len(lanes),)+(1,)*(mask.ndim-1))
        h,g=model.model.layers[i+1](h,**kwargs)
        ys=model.lm_head(model.model.norm(h)).float().chunk(len(lanes))
        gs=g.float().chunk(len(lanes))
        # Batched GEMM reduction order is an implementation property. Fall back
        # to standalone inputs if the control lane changes logits or gate values.
        y0,g0=suffix(model,data,i,hidden(data,i,candidates["nearest"][0]))
        parity=torch.equal(ys[0],y0) and torch.equal(gs[0],g0[0])
        for j,k in enumerate(subset,1):
            y,g=(ys[j],[gs[j]]) if parity else suffix(model,data,i,hidden(data,i,candidates[k][0]))
            records[k]=stats(data,i,y,g,p,log_teacher)
            records[k]["flips"]=candidates[k][1]
            records[k]["batched_control_bitwise_parity"]=parity


def stats(data,i,y,g,teacher,log_teacher):
    metrics = levels_metrics(data,i,y,g)
    log_student = y[:,:-1].double().log_softmax(-1)
    metrics["teacher_kl"] = (teacher*(log_teacher-log_student)).sum(-1).mean(1).tolist()
    return metrics


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--cache",type=Path,default=Path.home()/"Library/Caches/errorledger-olmoe")
    parser.add_argument("--out",type=Path,default=HERE/"spatial_results/trust.json")
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    i = 14
    prior=json.loads((HERE/"spatial_results/oracle.json").read_text())
    source=json.loads((ROOT/"rectification_v1/results/dev_inputs.json").read_text())
    items=source["items"][2:4]
    assert [x["id"] for x in items]==prior["evaluation_dev_ids"]
    ids=torch.tensor([x["ids"][:prior["length"]] for x in items])
    model=load_model(args.cache,torch.device("cpu"))
    start=perf_counter()
    data=capture(model,ids,[i])
    snap=data["snapshots"][i]
    row=snap.rows[snap.remote]
    x=snap.msgs[snap.remote]
    q,alt=packet_levels(x)
    h=hidden(data,i,q).requires_grad_(True)
    y,g=suffix(model,data,i,h)
    log_teacher=data["logits"][:,:-1].double().log_softmax(-1)
    p=log_teacher.exp()
    kl=(p*(log_teacher-y[:,:-1].double().log_softmax(-1))).sum(-1).mean()
    router=(g[0]-data["gates"][i+1]).square().mean()
    grads=[torch.autograd.grad(loss,h,retain_graph=j!=2)[0].float() for j,loss in enumerate([kl,router,nll(y,ids).mean()])]
    records={"nearest":stats(data,i,y.detach(),[z.detach() for z in g],p,log_teacher)}
    step=alt-q
    assert records["nearest"]["nll"]==prior["layers"][-1]["arms"]["nearest"]["nll"]
    with torch.no_grad():
        candidates={"nearest":(q,0)}
        for obj,grad in zip(["teacher","router","label"],grads):
            for count in [1,4,16,"block"]:
                mask=gradient_flip(step,row,grad) if count=="block" else select(step,grad,row,count)
                candidates[f"{obj}_{count}"]=(torch.where(mask,alt,q),int(mask.sum()))
        gen=torch.Generator().manual_seed(34114)
        for count in [1,4,16]:
            # Match per-packet counts to the teacher oracle, including trailing
            # prediction positions where its gradient vanishes.
            template=select(step,grads[0],row,count)
            chosen=torch.rand(q.shape,generator=gen).topk(count,dim=-1).indices
            keep=torch.arange(count)[None,:]<template.sum(-1)[:,None]
            mask=torch.zeros_like(q,dtype=torch.bool).scatter_(-1,chosen,keep)
            candidates[f"random_{count}"]=(torch.where(mask,alt,q),int(mask.sum()))
        run_candidates(model,data,i,candidates,p,log_teacher,records)
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(json.dumps(dict(layer=i,source_sha256=prior["source_sha256"],evaluation_dev_ids=prior["evaluation_dev_ids"],
        length=prior["length"],messages=len(x),seconds=perf_counter()-start,
        interpretation="Post-hoc development-only oracle trust-region diagnostic; impacts all senders jointly; each suffix reroutes.",
        arms=records),indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
