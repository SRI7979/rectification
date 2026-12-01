"""Interleave independent arms layer by layer to reuse resident mmap pages on CPU."""
import json
from dataclasses import asdict
from time import perf_counter
from types import MethodType
import torch
from common import runner,save,read
from communication import expert_forward,route

@torch.inference_mode()
def streams(model,batch,arms,factory):
    core=model.model
    t=perf_counter();x=core.embed_tokens(batch.ids)
    pos=torch.arange(x.shape[1])
    kw=dict(attention_mask=core._update_causal_mask(None,x,pos,None,False),position_ids=pos[None],
            use_cache=False,cache_position=pos,position_embeddings=core.rotary_emb(x,pos[None]))
    init=perf_counter()-t
    states={a:factory(a,batch.mask) for a in arms}
    h={a:x for a in arms};seconds={a:init for a in arms}
    for layer in core.layers:
        block=layer.mlp;original=block.forward
        for a in arms:
            st=states[a]; t=perf_counter()
            try:
                if a.method=="native":
                    hidden,logits=layer(h[a],output_router_logits=True,**kw)
                    st.record(*route(block,logits,hidden.dtype))
                else:
                    block.forward=MethodType(lambda b,x:expert_forward(b,x,st),block)
                    hidden=layer(h[a],**kw)[0]
                h[a]=hidden
            finally:
                block.forward=original
            seconds[a]+=perf_counter()-t
    for a in arms:
        t=perf_counter();logits=model.lm_head(core.norm(h.pop(a)))
        seconds[a]+=perf_counter()-t
        yield a,states.pop(a),logits,seconds[a]

def records(batch,state,y):
    routes=torch.stack(state.ids).reshape(16,*batch.ids.shape,8)
    if state.arm.method=="native":
        batch.ref,batch.routes=y,routes
    assert torch.equal(routes[0][batch.mask],batch.routes[0][batch.mask])
    items=[]
    for j,row in enumerate(batch.items):
        n=len(row["ids"]);a=y[j,:n].double()
        target=batch.ids[j,1:n]
        ce=a[:-1].logsumexp(1)-a[:-1].gather(1,target[:,None]).flatten()
        diff=a[:-1]-batch.ref[j,:n-1].double()
        ok=a[:-1].argmax(1)==target
        rt=routes[:,j,:n].sort(-1).values;ref=batch.routes[:,j,:n].sort(-1).values
        changed=(rt!=ref).any(-1)
        retained=(rt.unsqueeze(-1)==ref.unsqueeze(-2)).any(-1)
        item=dict(id=row["id"],cluster=row["cluster"],tokens=n-1,nll_sum=ce.sum().item(),
                  correct=int(ok.sum()),logit_sse=diff.square().sum().item(),n_logits=diff.numel(),
                  max_logit=diff.abs().max().item(),route_changed=int(changed.sum()),route_total=changed.numel(),
                  missing_experts=int((~retained).sum()),layer_changed=changed.sum(1).tolist())
        if "tail" in row:
            item["task_correct"]=int(ok[row["tail"]-1:].all())
            item["task_nll"]=ce[row["tail"]-1:].sum().item()
        if "choices" in row:
            choices=a[-1,row["choices"]];label=row["label"]
            item["task_correct"]=int(choices.argmax()==label)
            item["task_nll"]=(choices.logsumexp(0)-choices[label]).item()
        if state.layers:item["layers"]={k:[float(l[k][j]) for l in state.layers] for k in state.layers[0]}
        items.append(item)
    return items

def evaluate(model,items,arms,dest,factory):
    batch=runner.Batch(model,items,dest)
    reference=next(a for a in arms if a.method=="native")
    todo=[]
    for a in arms:
        path=dest/(a.key+".json")
        if not path.exists():
            todo.append(a)
            continue
        previous=read(path)
        if previous["input_sha256"]!=batch.tag or previous["arm"]!=json.loads(json.dumps(asdict(a))):
            raise ValueError(f"Cached run has a different input or configuration: {path}")
        assert [(r["id"],r["tokens"]) for r in previous["items"]]==[(i["id"],len(i["ids"])-1) for i in items]
    if not todo:return
    todo=[reference,*[a for a in todo if a!=reference]]
    # Modest groups cap aggregate state, hidden buffers and allocator pressure.
    for start in range(0,len(todo),6):
        for a,st,y,wall in streams(model,batch,todo[start:start+6],factory):
            data=records(batch,st,y)
            p=dest/(a.key+".json")
            if p.exists():
                old=read(p);assert old["input_sha256"]==batch.tag and old["items"]==data
            else:
                result=dict(arm=asdict(a),input_sha256=batch.tag,items=data,seconds=wall,
                        timing="interleaved_active_forward_seconds",store_update_seconds=st.store_seconds,
                        persistent_state_bytes=st.state_bytes,padded_positions=batch.ids.numel(),
                        real_positions=int(batch.mask.sum()))
                save(p,result)
                print(dest.name,a.key,"NLL",round(sum(i["nll_sum"] for i in data)/sum(i["tokens"] for i in data),5),
                      "active seconds",round(wall,1),flush=True)
            del y
