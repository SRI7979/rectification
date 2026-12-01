"""Development-only, single-layer, real-model discrete perturbation experiments."""
import argparse
from pathlib import Path
from time import perf_counter
import hashlib
import json
import sys

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "olmoe"), str(ROOT / "rectification_v1")]
from communication import expert_forward, route
from evaluate import load_model
from method import encode
from spatial import adjacent_levels, fit_direction, gate_direction, shape_codes


class Snapshot:
    mode = "capture"
    ranks = 8

    def record(self, weights, ids):
        pass

    def combine(self, values, ids, experts):
        n, _, h = values.shape
        keys = torch.arange(n)[:,None] * self.ranks + ids // (experts // self.ranks)
        active, inv = keys.flatten().unique(sorted=True, return_inverse=True)
        self.rows = active // self.ranks
        self.msgs = torch.zeros(len(active),h).index_add_(0,inv,values.flatten(0,1).float()).bfloat16().float()
        self.remote = active % self.ranks != self.rows % self.ranks
        return self.combine_decoded(self.msgs[self.remote])

    def combine_decoded(self, decoded):
        all_msgs = self.msgs.clone()
        all_msgs[self.remote] = decoded
        n = int(self.rows[-1])+1
        return torch.zeros(n,self.msgs.shape[1]).index_add_(0,self.rows,all_msgs).bfloat16()


@torch.no_grad()
def capture(model, ids, layers):
    kwargs, inputs, residuals, outputs = {}, {}, {}, {}
    hooks = []
    def save_kwargs(layer):
        def save(module, args, kw):
            kwargs[layer] = dict(kw)
        return save
    def save_input(store, layer):
        def save(module,args):
            store[layer] = args[0].detach()
        return save
    def save_output(layer):
        def save(module,args,out):
            outputs[layer] = out[0].detach()
        return save
    for i, layer in enumerate(model.model.layers):
        hooks.append(layer.register_forward_pre_hook(save_kwargs(i),with_kwargs=True))
        if i in layers:
            hooks.extend([layer.post_attention_layernorm.register_forward_pre_hook(save_input(residuals,i)),
                          layer.mlp.register_forward_pre_hook(save_input(inputs,i)),
                          layer.mlp.register_forward_hook(save_output(i))])
    try:
        result = model(ids,use_cache=False,output_router_logits=True)
    finally:
        for hook in hooks:
            hook.remove()
    logits = result.logits.detach().float()
    gates = [g.detach().float() for g in result.router_logits]
    snapshots = {}
    for i in layers:
        snapshots[i] = Snapshot()
        expert_forward(model.model.layers[i].mlp,inputs[i],snapshots[i])
    return dict(ids=ids,kwargs=kwargs,residuals=residuals,outputs=outputs,gates=gates,logits=logits,snapshots=snapshots)


def hidden(data,layer,decoded):
    return data["residuals"][layer] + data["snapshots"][layer].combine_decoded(decoded).reshape_as(data["residuals"][layer])


def suffix(model,data,layer,h):
    gates = []
    for i in range(layer+1,len(model.model.layers)):
        h, gate = model.model.layers[i](h,**data["kwargs"][i])
        gates.append(gate.float())
    return model.lm_head(model.model.norm(h)).float(),gates


def calibrate(model,data,i):
    layer = model.model.layers[i+1]
    static,left = gate_direction(layer.mlp.gate.weight)
    h = (data["residuals"][i] + data["outputs"][i]).requires_grad_(True)
    _, gate = layer(h,**data["kwargs"][i+1])
    signal = (gate.float() @ left).sum()
    pulled = torch.autograd.grad(signal,h)[0].float()
    return static, fit_direction(pulled)


def packet_levels(x):
    groups = x.reshape(len(x),-1,32)
    lo = groups.amin(-1,keepdim=True)
    hi = groups.amax(-1,keepdim=True)
    scale = ((hi-lo)/3).half().float()
    scale = scale.masked_fill(scale==0,1)
    zero = -lo / scale
    zero = torch.where((lo<0)&(hi>0),zero.round(),zero).half().float()
    code = (groups / scale + zero).round().clamp(0,3)
    near = ((code-zero)*scale)
    alt = adjacent_levels(groups,near,code,scale,zero,3)
    return near.reshape_as(x),alt.reshape_as(x)


def nll(logits,ids):
    return F.cross_entropy(logits[:,:-1].reshape(-1,logits.shape[-1]).double(),ids[:,1:].flatten(),reduction="none").reshape(len(ids),-1)


def rank(x):
    _, inv, counts = torch.unique(x.flatten(),sorted=True,return_inverse=True,return_counts=True)
    return (counts.cumsum(0) - (counts.float()+1)/2)[inv]


def correlation(a,b):
    c = torch.corrcoef(torch.stack([rank(a),rank(b)]))[0,1].item()
    return c if -1.000001 <= c <= 1.000001 else None


def gradient_flip(step,row,grad,group=32):
    score = (step * grad.reshape(-1,grad.shape[-1])[row]).reshape(len(row),-1,group)
    best,idx = score.min(-1,keepdim=True)
    return torch.zeros_like(score,dtype=torch.bool).scatter_(-1,idx,best<0).reshape_as(step)


def levels_metrics(data,layer,logits,gates):
    y = logits[:,:-1]
    ref = data["logits"][:,:-1]
    r = len(y)
    def ids(g):
        return F.softmax(g,dim=-1,dtype=torch.float32).topk(8).indices.sort(-1).values.reshape(r,-1,8)
    changed = [(ids(g)!=ids(t)).any(-1) for g,t in zip(gates,data["gates"][layer+1:])]
    delta = torch.stack(changed)
    margin = data["gates"][layer].topk(9).values
    margin = margin[:,7] - margin[:,8]
    next_delta = (gates[0]-data["gates"][layer+1]).square().mean(-1).sqrt()
    return dict(nll=nll(logits,data["ids"]).mean(1).tolist(),accuracy=(y.argmax(-1)==data["ids"][:,1:]).float().mean(1).tolist(),
                logit_rmse=(y-ref).square().mean((1,2)).sqrt().tolist(),next_route_changes=delta[0].sum(1).tolist(),
                suffix_route_changes=delta.sum((0,2)).tolist(),next_router_logit_rmse=next_delta.square().mean().sqrt().item(),
                current_margin_vs_next_router_rmse_spearman=correlation(margin,next_delta))


def experiment(model,data,i,static,effective):
    ids = data["ids"]
    with torch.no_grad():
        y,g = suffix(model,data,i,data["residuals"][i]+data["outputs"][i])
        assert torch.equal(y,data["logits"]) and all(torch.equal(a,b) for a,b in zip(g,data["gates"][i+1:]))
    snap = data["snapshots"][i]
    x = snap.msgs[snap.remote]
    near,alt = packet_levels(x)
    assert torch.equal(near,encode(x,2,32,"affine",2))
    row = snap.rows[snap.remote]
    # This leaf is the residual stream after the actual BF16 receive/add. Sender-level
    # proposals ignore the discontinuous derivative of BF16 rounding; actual forwards include it.
    h = hidden(data,i,near).requires_grad_(True)
    y,g = suffix(model,data,i,h)
    p = data["logits"][:,:-1].softmax(-1)
    student = y[:,:-1].log_softmax(-1)
    objectives = [nll(y,ids).mean(), -(p*student).sum(-1).mean(), (g[0]-data["gates"][i+1]).square().mean()]
    grads = [torch.autograd.grad(loss,h,retain_graph=j<2)[0].float() for j,loss in enumerate(objectives)]
    del y,g,objectives,student,p
    step = alt-near
    masks = {name:gradient_flip(step,row,grad) for name,grad in zip(["oracle_nll","oracle_teacher","oracle_next_router"],grads)}
    start = perf_counter()
    masks["static_router"] = shape_codes(x,near,alt,static)
    masks["calibrated_router"] = shape_codes(x,near,alt,effective)
    spatial_shape_seconds = (perf_counter()-start)/2
    random = torch.Generator().manual_seed(34100+i)
    shape = masks["oracle_nll"].reshape(len(row),-1,32)
    rnd_idx = torch.randint(32,(*shape.shape[:-1],1),generator=random)
    masks["random"] = torch.zeros_like(shape).scatter_(-1,rnd_idx,shape.any(-1,keepdim=True)).reshape_as(x)
    modes = {"native":None,"grouped":x,"nearest":near}
    modes.update({k:torch.where(mask,alt,near) for k,mask in masks.items()})
    records = {}
    with torch.no_grad():
        for mode,decoded in modes.items():
            if decoded is None:
                y,g = data["logits"],data["gates"][i+1:]
            else:
                y,g = suffix(model,data,i,hidden(data,i,decoded))
            r = levels_metrics(data,i,y,g)
            r["flips"] = int(masks[mode].sum()) if mode in masks else 0
            if decoded is not None:
                r["message_rmse"] = (decoded-x).square().mean().sqrt().item()
                r["predicted_delta_nll_from_nearest"] = ((hidden(data,i,decoded).float()-h.detach().float())*grads[0]).sum().item()
            records[mode] = r
    margin = data["gates"][i].topk(9).values
    margin = margin[:,7]-margin[:,8]
    return dict(layer=i,messages=len(x),scored_targets_per_item=ids.shape[1]-1,per_item_suffix_route_denominator=(15-i)*ids.shape[1],
                parity_native_suffix=True,parity_frozen_codec=True,shape_seconds_per_direction=spatial_shape_seconds,
                cosine_static_calibrated=abs(torch.dot(static,effective).item()),
                current_margin_vs_nll_grad_norm_spearman=correlation(margin,grads[0].norm(dim=-1)),arms=records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache",type=Path,default=Path.home()/"Library/Caches/errorledger-olmoe")
    ap.add_argument("--out",type=Path,default=HERE/"spatial_results")
    ap.add_argument("--layers",type=int,nargs="+",default=[6,14])
    ap.add_argument("--length",type=int,default=16)
    args = ap.parse_args()
    if args.length % 8 or args.length>96 or args.length<8:
        raise ValueError("use a multiple of eight validation tokens, 8 through 96")
    args.out.mkdir(exist_ok=True,parents=True)
    if (args.out/"oracle.json").exists():
        raise FileExistsError("choose a fresh output directory")
    torch.set_num_threads(4)
    torch.manual_seed(34001)
    dev = ROOT/"rectification_v1/results/dev_inputs.json"
    items = json.loads(dev.read_text())["items"][:4]
    ids = torch.tensor([item["ids"][:args.length] for item in items])
    model = load_model(args.cache,torch.device("cpu"))
    start = perf_counter()
    calibration = capture(model,ids[:2],args.layers)
    directions = {i:calibrate(model,calibration,i) for i in args.layers}
    del calibration
    torch.save({str(i):{"static":v[0],"calibrated":v[1]} for i,v in directions.items()},args.out/"directions.pt")
    data = capture(model,ids[2:],args.layers)
    records = []
    for i,(s,e) in directions.items():
        record = experiment(model,data,i,s,e)
        records.append(record)
        print(i,{k:round(sum(v["nll"])/2,5) for k,v in record["arms"].items()},flush=True)
    out = dict(dataset="WikiText-2 validation only",source_sha256=hashlib.sha256(dev.read_bytes()).hexdigest(),
               calibration_ids=[r["id"] for r in items[:2]],evaluation_dev_ids=[r["id"] for r in items[2:]],
               length=args.length,threads=4,torch=torch.__version__,seconds=perf_counter()-start,layers=records)
    (args.out/"oracle.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")

if __name__ == "__main__":
    main()
