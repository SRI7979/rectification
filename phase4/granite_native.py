"""Unchanged Granite native forward versus instrumented no-codec forward."""
import hashlib
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from types import MethodType
from unittest.mock import patch
import torch
import transformers
from safetensors.torch import load_file
from transformers import AutoTokenizer, GraniteMoeConfig, GraniteMoeForCausalLM
from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeRotaryEmbedding
from granite_prepare import CACHE, RESULT, REV

def load():
    torch.manual_seed(1729)
    torch.set_num_threads(int(os.getenv("GRANITE_THREADS","4")))
    config=GraniteMoeConfig.from_pretrained(CACHE,local_files_only=True)
    config._attn_implementation="eager"
    with torch.device("meta"):
        model=GraniteMoeForCausalLM(config)
    state={}
    for shard in sorted(CACHE.glob("*.safetensors")):
        values=load_file(str(shard),device="cpu")
        assert not (state.keys() & values.keys())
        assert all(v.dtype==torch.bfloat16 for v in values.values())
        state.update(values)
    if "lm_head.weight" not in state and config.tie_word_embeddings:
        state["lm_head.weight"]=state["model.embed_tokens.weight"]
    if config.tie_word_embeddings:
        assert torch.equal(state["lm_head.weight"],state["model.embed_tokens.weight"])
    model.load_state_dict(state,assign=True,strict=True)
    model.tie_weights()
    assert model.lm_head.weight is model.model.embed_tokens.weight
    for name,mod in list(model.named_modules()):
        if isinstance(mod,GraniteMoeRotaryEmbedding):
            parent_name,attr=name.rsplit(".",1)
            setattr(model.get_submodule(parent_name),attr,GraniteMoeRotaryEmbedding(config,device="cpu"))
    assert all(t.device.type=="cpu" for t in [*model.buffers(),*model.parameters()])
    return model.eval()

def slots(block,h):
    """Compute the publisher's gated expert returns in its native sorted order."""
    batch,length,width=h.shape
    flat=h.reshape(-1,width)
    order,index,weights,counts,logits=block.router(flat)
    first,gate=block.input_linear(flat[index],counts).chunk(2,-1)
    y=block.output_linear(block.activation(first)*gate,counts)*weights[:,None]
    return order,index,weights,counts,logits,y

def no_codec(block,h):
    order,index,weights,counts,logits,y=slots(block,h)
    flat=h.new_zeros(h.numel()//h.shape[-1],h.shape[-1])
    return flat.index_add(0,index,y).view_as(h),logits

def actual_routing(result):
    order,index,gates,counts,logits=result
    experts=torch.repeat_interleave(torch.arange(len(counts)),torch.tensor(counts))
    sorted_ids=torch.empty_like(order)
    sorted_ids[order]=experts
    weights=torch.empty_like(gates)
    weights[order]=gates
    return sorted_ids.view(len(logits),-1),weights.view(len(logits),-1),logits

def forward(model,ids,adapter=None):
    """Call the normal LM entry point with full live routing and capture actual gate assignments."""
    traces=[]
    with ExitStack() as stack:
        for layer in model.model.layers:
            block=layer.block_sparse_moe
            handle=block.router.register_forward_hook(lambda mod,inputs,out:traces.append(actual_routing(out)))
            stack.callback(handle.remove)
            if adapter is not None:
                stack.enter_context(patch.object(block,"forward",MethodType(adapter,block)))
        logits=model(ids,use_cache=False).logits
    return logits,traces

def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

@torch.inference_mode()
def parity():
    model=load()
    tok=AutoTokenizer.from_pretrained(CACHE,local_files_only=True)
    prompts=["The small boat returned to the harbor just before sunset.",
             "Summer rain fell for hours. By morning, the creek was full, and the path had disappeared."]
    rows=[]
    for prompt in prompts:
        ids=tok(prompt,return_tensors="pt",add_special_tokens=False).input_ids
        ref,rt=forward(model,ids)
        rebuilt,tt=forward(model,ids,no_codec)
        assert len(rt)==len(tt)==24 and torch.equal(ref,rebuilt)
        for expert_ids,gates,router_logits in rt:
            scores,expected_ids=router_logits.topk(8,dim=-1)
            assert torch.equal(expert_ids,expected_ids)
            assert torch.equal(gates,torch.softmax(scores,dim=-1).to(gates.dtype))
        all_routes=[torch.stack([v[i] for v in rt]) for i in range(3)]
        for i,v in enumerate(all_routes):
            assert torch.equal(v,torch.stack([t[i] for t in tt]))
        rows.append(dict(prompt=prompt,ids=ids.tolist()[0],logit_sha256=digest(ref),
                         native_logit_dtype=str(ref.dtype),logit_max_error=0,
                         router_max_error=0,gate_max_error=0,top8_mismatches=0,
                         route_gate_router_sha256=[digest(v) for v in all_routes]))
    result=dict(model=REV,torch=str(torch.__version__),transformers=transformers.__version__,
                attention="eager",parameter_count=sum(p.numel() for p in model.parameters()),samples=rows)
    path=RESULT/"parity.json"
    if path.exists():assert json.loads(path.read_text())==result
    else:path.write_text(json.dumps(result,indent=2)+"\n")
    print("Passed native forward, 24-layer router logits, selected IDs and gates parity",flush=True)

if __name__=="__main__":
    parity()
