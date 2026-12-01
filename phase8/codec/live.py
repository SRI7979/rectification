"""Live per-layer packet schedules on frozen expert blocks. Each method owns one full forward."""
from contextlib import ExitStack
from dataclasses import dataclass, replace
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/"phase7/frontier"))
import model as prior
import packets

DEPTH={"olmoe":16,"granite":24}
WIDTH={"olmoe":2048,"granite":1024}
ENCODE=prior.side.encode4
DECODE=prior.side.decode4
PREDICT=prior.side.make_predictions
WEIGHTS=prior.side.weights


@dataclass(frozen=True)
class Method:
    name:str
    layers:tuple
    prediction=""  # Attribute used by Phase 7's optional integer-kernel hook.


def layer_spec(dispatch,returns,pred=False,feedback=False):
    return {"dispatch":dispatch,"return":returns,"pred":pred,"feedback":feedback}


def baselines(model):
    schedules={}
    for name,d,r,p,f in (
        ("bf16_grouped","bf16","bf16",False,False),("fp8_fp8","fp8","fp8",False,False),
        ("nv4_nv4","nv4","nv4",False,False),("mx4_mx4","mx4","mx4",False,False),
        ("int4_int4","int4","int4",False,False),("fp8_ordinary4","fp8","fit4",False,False),
        ("fp8_pred4","fp8","fit4",True,False),("fp8_pred_cr4","fp8","fit4",True,True)):
        schedules[name]=[layer_spec(d,r,p,f)]*DEPTH[model]
    return schedules


def methods(model,table):
    if "bf16_grouped" not in table:
        raise ValueError("Grouped BF16 reference is required")
    if table["bf16_grouped"] != baselines(model)["bf16_grouped"]:
        raise ValueError("Grouped reference schedule was modified")
    output=[]
    for name in ["bf16_grouped",*(k for k in table if k!="bf16_grouped")]:
        layers=table[name]
        if len(layers)!=DEPTH[model]:
            raise ValueError(f"Wrong layer count for {name}")
        for l in layers:
            if (set(l)!={"dispatch","return","pred","feedback"} or l["dispatch"] not in {"bf16","fp8",*packets.FORMATS}
                    or l["return"] not in {"bf16","fp8","fit4","rot3","fixed4",*packets.FORMATS}
                    or l["pred"] not in (False,True,"route") or type(l["feedback"])!=bool):
                raise ValueError(f"Unsupported layer specification {l}")
        output.append(Method(name,tuple(layers)))
    return output


def block_return(kind,u,rows,peers,l):
    values=u.bfloat16()
    empty=values[:,:0]
    encode=packets.encode if kind in packets.FORMATS else packets.legacy.encode
    return encode(values,empty.long(),empty,empty,rows,peers,l,kind,True)


@lru_cache(maxsize=1)
def fixed_codec():
    path = ROOT/"phase8/schedules/fixed.py"
    spec = importlib.util.spec_from_file_location("phase8_fixed_codec", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class Capture:
    """Record one real remote pair per article per layer for development without altering messages."""
    def __init__(self,docs):
        self.docs=docs;self.values={}

    def choose(self,mask,keys,layer):
        chunk=mask.shape[1]
        loc=[]
        for i in range(len(self.docs)):
            choices=torch.where(keys//8//chunk==i)[0]
            if len(choices):
                loc.append(choices[(19*layer+3*i+7)%len(choices)].item())
        return torch.tensor(loc,dtype=torch.long)

    def fields(self,layer,mask,buckets,hidden,keys,sp):
        loc=self.choose(mask,keys,layer)
        n=len(loc);width=hidden.shape[-1]
        h=torch.empty(n,width,dtype=torch.bfloat16);e=torch.full((n,8),-1,dtype=torch.int16);g=torch.zeros(n,8,dtype=torch.bfloat16)
        for bucket in buckets:
            hit=(loc[:,None]==bucket.keys[None,:]).nonzero()
            if len(hit):
                a,b=hit.T
                x,ids,gw,*_=bucket.sender
                h[a]=x[b];e[a,:ids.shape[1]]=ids[b].short();g[a,:ids.shape[1]]=gw[b]
        self.values[layer]=dict(loc=loc,key=keys[loc],x=h,home_x=hidden[keys[loc]//8].clone(),ids=e,
                                gates=g,pred=sp[loc].clone(),u=torch.empty(n,width),cursor=0)
    def collect(self,layer,u,wire):
        a=self.values[layer];cursor=a["cursor"]
        hit=(a["loc"]>=cursor)&(a["loc"]<cursor+len(u))
        select=a["loc"][hit]-cursor
        if "wire" not in a:a["wire"]=torch.empty((len(a["loc"]),wire.shape[1]),dtype=torch.uint8)
        a["u"][hit]=u[select];a["wire"][hit]=torch.from_numpy(wire)[select]
        a["cursor"]+=len(u)


class State(prior.side.Forward):
    def __init__(self,method,mask,model,capture):
        super().__init__(None,mask)
        self.method=method;self.model=model;self.capture=capture

    def run(self,block,h):
        i=len(self.ids);spec=self.method.layers[i]
        ret=spec["return"];fb=spec["feedback"];pred=spec["pred"]
        entropy = ret=="fixed4"
        specialized=entropy or ret in packets.FORMATS or (ret=="fp8" and fb)
        if entropy:
            coder = fixed_codec()
            variable_bytes = np.zeros(len(self.mask), dtype=np.int64)
            packet = None
        if fb:kind="cr"
        elif ret=="bf16":kind="grouped"
        elif ret=="fp8":kind="fp8"
        else:kind="fitted"
        self.cfg=prior.side.Config(self.method.name,spec["dispatch"],kind,"shared32" if pred else "")
        ordinary=replace(prior.fitted,bits=3 if ret=="rot3" else 4,group=64,rot=128 if ret=="rot3" else 0)
        codec=prior.cr(ordinary) if fb else ordinary
        saved=self.store
        if not fb:self.store=None
        def pack(u,arm,r,s,l):
            nonlocal packet
            if entropy:
                packet = coder.encode(u,r,s,self.model,l,predictive=bool(pred))
                assert np.sum(packet.lengths)==len(packet.records)
                np.add.at(variable_bytes, (r//self.mask.shape[1]).numpy(), packet.lengths)
                # Phase 6 checks routing headers and counts a common pitch. Variable physical
                # pitches are counted directly above and replace that field after the layer.
                return packet.headers
            wire=block_return(ret,u,r,s,l) if specialized else ENCODE(u,arm,r,s,l)
            if self.capture:self.capture.collect(l,u,wire)
            return wire
        def unpack(wire,arm,width,l):
            if entropy:
                assert np.array_equal(wire,packet.headers)
                return coder.decode(packet,self.model,l,predictive=bool(pred))
            if not specialized:return DECODE(wire,arm,width,l)
            decoder=packets.decode if ret in packets.FORMATS else packets.legacy.decode
            return decoder(wire,l,width,len(block.experts),True)[2].float()
        def predict(cfg,buckets,hidden,logits,keys,l):
            sp,hp=PREDICT(cfg,buckets,hidden,logits,keys,l)
            if self.capture:self.capture.fields(l,self.mask,buckets,hidden,keys,sp)
            return sp,hp
        try:
            with ExitStack() as ctx:
                ctx.enter_context(patch.object(prior.side,"dispatch",packets.dispatch))
                if kind in ("fitted","cr"):ctx.enter_context(patch.dict(prior.side.CODECS,{kind:codec}))
                if self.capture or specialized:
                    ctx.enter_context(patch.object(prior.side,"encode4",pack))
                    ctx.enter_context(patch.object(prior.side,"decode4",unpack))
                if self.capture:ctx.enter_context(patch.object(prior.side,"make_predictions",predict))
                weights=prior.granite_weights if self.model=="granite" else WEIGHTS
                if pred=="route":
                    ctx.enter_context(patch.object(prior.side,"weights",lambda name,l:weights("mean",l)))
                elif self.model=="granite":
                    ctx.enter_context(patch.object(prior.side,"weights",weights))
                if self.model=="granite":
                    block=prior.Facade(block)
                    ctx.enter_context(patch.object(prior.side,"route",lambda facade,logits,dtype:facade.route))
                result=super().run(block,h)
                if entropy:
                    table_bytes = 56*(32+4)
                    share, remainder = divmod(table_bytes,len(variable_bytes))
                    table_per_article = [share+int(j<remainder) for j in range(len(variable_bytes))]
                    self.layers[-1]["return_table_bytes"] = table_per_article
                    self.layers[-1]["return_bytes"] = (variable_bytes+table_per_article).tolist()
        finally:
            if not fb:self.store=saved
        return result


def metrics(y,rt,ref,ref_rt,labels):
    if len(labels)<=256:return prior.metric(y,rt,ref,ref_rt,labels)
    ans={}; step=128
    for start in range(0,len(labels),step):
        end=min(start+step,len(labels))
        # Route sets include the unscored final input position.
        last=end+int(end==len(labels))
        row=prior.metric(y[start:end],rt[:,start:last],ref[start:end],ref_rt[:,start:last],labels[start:end])
        for key,val in row.items():
            ans[key]=max(ans.get(key,0.),val) if key=="max_abs" else ans.get(key,0)+val
    return ans


@torch.inference_mode()
def score(net,model,docs,table,save_captures=False):
    batch=prior.shared.runner.Batch(net,docs,HERE)
    if len(docs)*batch.ids.shape[1]*(len(table))>50000:raise ValueError("Reduce batch size for long-context scoring")
    captures={name:Capture(docs) for name in ("fp8_ordinary4","fp8_pred4") if save_captures and name in table}
    def init(method,mask,model,endpoint):
        return State(method,mask,model,captures.get(method.name))
    results={}
    with patch.object(prior,"State",init):
        for method,y,st in prior.outputs(net,model,batch,methods(model,table)):
            rt=torch.stack(st.ids).reshape(-1,*batch.ids.shape,8)
            if method.name=="bf16_grouped":reference,route_reference=y,rt
            assert torch.equal(rt[0][batch.mask],route_reference[0][batch.mask])
            per=[]
            for ix,d in enumerate(docs):
                n=len(d["ids"]); width=WIDTH[model]
                r=metrics(y[ix,:n-1],rt[:,ix,:n],reference[ix,:n-1],route_reference[:,ix,:n],batch.ids[ix,1:n])
                layers={}
                for k in ("dispatch_bytes","return_bytes","messages","signal_sse","prediction_sse","quantization_sse",
                          "mismatch_sse","return_error_sse","prediction_signal_sse"):
                    layers[k]=[l[k][ix] for l in st.layers]
                layers["return_table_bytes"] = [l.get("return_table_bytes",[0]*len(docs))[ix] for l in st.layers]
                slots=[]
                for j,sp in enumerate(method.layers):
                    db,rb,nt=(layers[k][j] for k in ("dispatch_bytes","return_bytes","messages"))
                    assert all(v==int(v) for v in (db,rb,nt))
                    meta=int(db)-int(nt)*(16+packets.payload_size(sp["dispatch"],width))
                    assert meta%3==0 and nt<=meta//3<=8*nt
                    if sp["return"]=="fixed4":
                        table = layers["return_table_bytes"][j]
                        assert rb-table >= nt*(16+4+4) and (rb-table)%4==0
                    else:
                        assert rb==nt*(16+packets.payload_size(sp["return"],width))
                    slots.append(meta//3)
                assert not any(layers["mismatch_sse"])
                r.update(id=d["id"],cluster=d["cluster"],layers=layers,remote_expert_slots=sum(slots),
                         dispatch_bytes=int(sum(layers["dispatch_bytes"])),return_bytes=int(sum(layers["return_bytes"])),
                         messages=int(sum(layers["messages"])),state_peak_bytes=max(l["private_state_bytes"] for l in st.layers),
                         padded_positions=batch.ids.numel(),layer_route_changes=(rt[:,ix,:n].sort(-1).values!=route_reference[:,ix,:n].sort(-1).values).any(-1).sum(1).tolist())
                assert sum(r["layer_route_changes"])==r["route_changed"]
                per.append(r)
            results[method.name]=per
    return results,batch.tag,captures
