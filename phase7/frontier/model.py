"""Physical CPU packet scorer using the frozen expert implementations and private per-arm state."""
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import sys
from types import MethodType
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase6/sideinfo"))
import shared
import layer as side
from granite import Facade
from granite_fit import weights as granite_weights
from granite_native import load as load_granite
from live_api import metric
from study4 import cr, fitted
from wire4 import parts4


@dataclass(frozen=True)
class Method:
    name: str
    dispatch: str
    bits: int
    prediction: str = ""
    feedback: bool = False

    @property
    def codec(self):
        if not self.bits:
            return None
        arm = replace(fitted, bits=self.bits, group=64, rot=128 if self.bits==3 else 0)
        return cr(arm) if self.feedback else arm

    def spec(self):
        return asdict(self) | {"return_codec": asdict(self.codec) if self.bits else None}


GROUPED = Method("bf16_grouped","bf16",0)
JOINT = Method("fp8_fp8","fp8",0)
FACTOR = [Method(f"fp8_{name}{bits}", "fp8", bits, "shared32" if pred else "", fb)
          for bits in (4,3) for name,pred,fb in
          (("ordinary",False,False),("cr",False,True),("pred",True,False),("pred_cr",True,True))]
METHODS = {m.name:m for m in [GROUPED,JOINT,*FACTOR]}
FIXED = Method("fp8_fixed_cr4","fp8",4,"integer32",True)

def load(model,threads):
    from environment4 import seed_model
    obj = load_granite() if model=="granite" else seed_model(shared.CACHE4)
    torch.set_num_threads(threads)
    return obj


class State(side.Forward):
    def __init__(self,method,mask,model,endpoint=None):
        self.method=method
        self.model=model
        self.endpoint=endpoint
        kind = ("cr" if method.feedback else "fitted") if method.bits else ("fp8" if method==JOINT else "grouped")
        # Both predictor fields are decoded independently by Phase 6. The optional
        # integer hook replaces only the prediction function, leaving routing and bytes intact.
        config = side.Config(method.name,method.dispatch,kind,"shared32" if method.prediction else "")
        super().__init__(config,mask)

    def run(self,block,h):
        contexts = ExitStack()
        with contexts:
            if self.method.bits:
                contexts.enter_context(patch.dict(side.CODECS,{self.cfg.returns:self.method.codec}))
            if self.endpoint is not None and self.method.prediction:
                contexts.enter_context(patch.object(side,"make_predictions",self.endpoint))
            if self.model=="granite":
                contexts.enter_context(patch.object(side,"route",lambda facade,logits,dtype:facade.route))
                contexts.enter_context(patch.object(side,"weights",granite_weights))
                block=Facade(block)
            return super().run(block,h)


def integer_endpoint(model):
    sys.path.insert(0,str(ROOT/"phase7/integer"))
    from fixed import get_predictor
    def predict(cfg,buckets,hidden,logits,keys,layer):
        w=get_predictor(model,layer)
        sp=torch.empty((len(keys),hidden.shape[1]),dtype=torch.float32)
        hp=torch.empty_like(sp)
        for b in buckets:
            x,e,g,s,_=b.sender
            sp[b.keys]=w.sender(x,e,g,s)
            x,e,g,s,_=b.owner
            hp[b.keys]=w.home(x,e,g,s)
        assert torch.equal(sp,hp)
        return sp,hp
    return predict


@torch.inference_mode()
def outputs(net,model,batch,methods):
    core=net.model
    h=core.embed_tokens(batch.ids)
    if model=="granite":
        h=h*core.embedding_multiplier
    pos=torch.arange(batch.ids.shape[1])
    kw=dict(attention_mask=core._update_causal_mask(None,h,pos,None,False),position_ids=pos[None],
            use_cache=False,cache_position=pos,position_embeddings=core.rotary_emb(h,pos[None]))
    state={m.name:State(m,batch.mask,model,integer_endpoint(model) if m.prediction=="integer32" else None)
           for m in methods}
    hidden={m.name:h.clone() for m in methods}
    for layer in core.layers:
        block=layer.mlp if model=="olmoe" else layer.block_sparse_moe
        for name,st in state.items():
            with patch.object(block,"forward",MethodType(lambda b,x:st.run(b,x),block)):
                hidden[name]=layer(hidden[name],**kw)[0]
    for m in methods:
        z=net.lm_head(core.norm(hidden.pop(m.name)))
        if model=="granite":
            z=z/net.config.logits_scaling
        yield m,z,state.pop(m.name)


def bytes_per_return(method,width):
    if method.bits:
        return tuple(parts4(method.codec,width))
    if method==JOINT:
        return (width,2*(width//128),16)
    return (2*width,0,16)


def article_stats(y,rt,base,base_routes,doc,i,batch,st,width):
    n=len(doc["ids"])
    result=metric(y[i,:n-1],rt[:,i,:n],base[i,:n-1],base_routes[:,i,:n],batch.ids[i,1:n])
    changed=(rt[:,i,:n].sort(dim=-1).values!=base_routes[:,i,:n].sort(dim=-1).values).any(-1)
    result["layer_route_changes"]=changed.sum(-1).tolist()
    article={k:[layer[k][i] for layer in st.layers] for k in
             ("dispatch_bytes","return_bytes","messages","signal_sse","prediction_sse","quantization_sse",
              "mismatch_sse","return_error_sse","prediction_signal_sse")}
    code,params,head=bytes_per_return(st.method,width)
    dispatch_vec=width+2*(width//128) if st.method.dispatch=="fp8" else 2*width
    slots=[]
    for db,rb,nt in zip(article["dispatch_bytes"],article["return_bytes"],article["messages"]):
        assert int(nt)==nt and int(db)==db and int(rb)==rb
        extra=int(db)-int(nt)*(16+dispatch_vec)
        assert extra%3==0 and nt<=extra//3<=8*nt
        assert int(rb)==int(nt)*(code+params+head)
        slots.append(extra//3)
    assert not any(article["mismatch_sse"])
    result.update(id=doc["id"],cluster=doc["cluster"],layers=article,
                  remote_expert_slots=sum(slots),dispatch_bytes=int(sum(article["dispatch_bytes"])),
                  return_bytes=int(sum(article["return_bytes"])),messages=int(sum(article["messages"])))
    return result


@torch.inference_mode()
def score(net,model,docs,methods):
    assert methods[0]==GROUPED and len({m.name for m in methods})==len(methods)
    batch=shared.runner.Batch(net,docs,HERE)
    data={}
    for method,y,st in outputs(net,model,batch,methods):
        rt=torch.stack(st.ids).reshape(-1,*batch.ids.shape,8)
        if method==GROUPED:
            reference,route_reference=y,rt
        assert torch.equal(rt[0][batch.mask],route_reference[0][batch.mask])
        data[method.name]=[article_stats(y,rt,reference,route_reference,d,i,batch,st,net.config.hidden_size)
                           for i,d in enumerate(docs)]
    return data,batch.tag
