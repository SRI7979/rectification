"""Opt-in eager CPU-assisted quality simulation on vLLM 0.24 modular DP=EP=8, TP=1.

This adapter needs local CUDA hosts when actually served. No GPU serving measurements
were made for the release. Stock ModelOpt is a separate control, see serve.py.
"""
from contextvars import ContextVar
from functools import wraps
import logging
import os
from pathlib import Path
import re

import torch
from vllm.distributed import get_dp_group,get_ep_group,get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import MoEPrepareAndFinalizeNaiveDPEPModular
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import TopKWeightAndReduceContiguous,TopKWeightAndReduceDelegate
from vllm.v1.worker.gpu_worker import Worker as VllmWorker
from grouped import Adapter

active=ContextVar("rectification_vllm_grouped",default=None)

def require(ok,why):
    if not ok:raise RuntimeError("Rectification eager adapter: "+why)

def source_layout(rows,device):
    dp,ep,tp=get_dp_group(),get_ep_group(),get_tp_group()
    require(dp.world_size==ep.world_size==8 and tp.world_size==1 and dp.rank_in_group==ep.rank_in_group,"DP=EP=8 and TP=1 required")
    meta=get_forward_context().dp_metadata
    require(meta is not None,"all-gather row counts unavailable")
    sizes=meta.get_chunk_sizes_across_dp_rank()
    require(sizes is not None and len(sizes)==8 and sum(sizes)==rows,"all-gather row extents differ from metadata")
    home=torch.repeat_interleave(torch.arange(8),torch.tensor(list(sizes),dtype=torch.long))
    return home.to(device),dp.rank_in_group

def install_boundary(obj):
    require(type(obj) is MoEPrepareAndFinalizeNaiveDPEPModular and not obj.is_sequence_parallel and not obj.supports_async(),
            "a synchronous allgather_reducescatter modular backend with sequence parallelism disabled is required")
    if getattr(obj,"_rect8_installed",False):return
    upstream=obj.prepare
    @wraps(upstream)
    def prepare(a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant=False):
        state=active.get();adapter=state["adapter"]
        require(not apply_router_weight_on_input and quant_config.quant_dtype is None and getattr(obj,"_lora_context",None) is None,
                "BF16 post-expert gated execution with LoRA disabled required")
        require(num_experts==adapter.experts and a1.dtype==torch.bfloat16,"model expert count or activation dtype differs")
        ids,gates=state["retained"]
        require(torch.equal(topk_ids,ids) and torch.equal(topk_weights.bfloat16(),gates),"route order changed between modular entry and prepare")
        # Native experts and the predictive codec see the same BF16-rounded gate values.
        x,s,meta,ids_g,gates_g=upstream(a1,gates.to(topk_weights.dtype),topk_ids,num_experts,expert_map,False,quant_config,defer_input_quant)
        require(s is None and meta is None and x.ndim==2 and ids_g is not None and gates_g is not None,"unsupported gathered operands")
        home,rank=source_layout(len(x),x.device)
        require(int((home==rank).sum().item())==len(a1) and torch.equal(ids_g[home==rank],ids) and torch.equal(gates_g[home==rank].bfloat16(),gates),
                "gather order could not be reconciled with retained owner metadata")
        local=torch.where(expert_map>=0)[0] if expert_map is not None else None
        first=rank*(num_experts//8)
        require(local is not None and torch.equal(local,torch.arange(first,first+num_experts//8,device=local.device)),
                "contiguous eight-way expert placement required")
        state.update(home=home,rank=rank,prepared=True)
        return adapter.dispatch(x,home,rank),s,meta,ids_g,gates_g
    def finalize(output,fused_expert_output,topk_weights,topk_ids,apply_router_weight_on_input,weight_and_reduce_impl):
        state=active.get();require(state["prepared"] and not state["finished"],"missing or duplicate prepare/finalize")
        adapter=state["adapter"];rank=state["rank"];home=state["home"]
        reducer=TopKWeightAndReduceContiguous() if isinstance(weight_and_reduce_impl,TopKWeightAndReduceDelegate) else weight_and_reduce_impl
        # Copy the stock rank-local operation, then insert Q/DQ on the actual combine operand.
        partial=reducer.apply(output=None,fused_expert_output=fused_expert_output,topk_weights=topk_weights,topk_ids=topk_ids,
                              apply_router_weight_on_input=apply_router_weight_on_input)
        q=adapter.encode_return(partial,topk_ids,topk_weights,home,rank)
        restored=get_ep_group().combine(q,is_sequence_parallel=False)
        if adapter.bias is not None:
            ids,gates=state["retained"];own=torch.full((len(ids),),rank,dtype=torch.long,device=ids.device)
            for remote in range(8):
                if remote!=rank:restored+=adapter.owner_single(ids,gates,own,remote)
        output.copy_(restored);state["finished"]=True
    obj.prepare=prepare;obj.finalize=finalize;obj._rect8_installed=True

def wrap(layer,adapter):
    original=layer.forward_modular
    @wraps(original)
    def modular(x,topk_weights,topk_ids,*args,**kwargs):
        kernel=getattr(layer.quant_method,"moe_kernel",None)
        require(kernel is not None,"modular MoE kernel unavailable")
        install_boundary(kernel.prepare_finalize)
        require(topk_ids.ndim==2 and topk_ids.shape==(len(x),8),"top-eight global expert ids required")
        state=dict(adapter=adapter,retained=(topk_ids.clone(),topk_weights.bfloat16().clone()),prepared=False,finished=False)
        reset=active.set(state)
        try:out=original(x,topk_weights,topk_ids,*args,**kwargs)
        finally:active.reset(reset)
        require(state["finished"],"kernel bypassed the audited prepare/finalize path")
        return out
    def monolithic(*args,**kwargs):raise RuntimeError("Frozen policies require global top-eight route metadata in a modular MoE kernel")
    layer.forward_modular=modular;layer.forward_monolithic=monolithic

class Worker(VllmWorker):
    def load_model(self,*,load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        model=os.environ["RECT8_GROUP_MODEL"];role=os.environ["RECT8_GROUP_ROLE"];root=Path(os.environ["RECT8_GROUP_ROOT"])
        seen=set()
        for module in self.get_model().modules():
            if not isinstance(module,RoutedExperts):continue
            match=re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)",module.layer_name)
            require(match is not None,"unrecognized layer name "+module.layer_name)
            index=int(match[1]);require(index not in seen,"duplicate routed expert owner")
            seen.add(index);wrap(module,Adapter(model,role,root,index))
        require(seen==set(range(16 if model=="olmoe" else 24)),"model does not expose every routed layer")
        logging.getLogger(__name__).info("Rectification %s %s attached to %d modular layers",model,role,len(seen))
