"""Validate the memory-mapped model against Hugging Face's standard weight loader."""
import json
import torch
from transformers import AutoModelForCausalLM
from granite_native import digest, forward
from granite_prepare import CACHE, RESULT,REV

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    ref=json.loads((RESULT/"parity.json").read_text())["samples"]
    model=AutoModelForCausalLM.from_pretrained(CACHE,torch_dtype=torch.bfloat16,
        local_files_only=True,attn_implementation="eager",low_cpu_mem_usage=False).eval()
    results=[]
    for row in ref:
        y,trace=forward(model,torch.tensor([row["ids"]]))
        route=[digest(torch.stack([v[j] for v in trace])) for j in range(3)]
        assert digest(y)==row["logit_sha256"] and route==row["route_gate_router_sha256"]
        results.append(dict(tokens=len(row["ids"]),logit_sha256=digest(y),route_gate_router_sha256=route))
    data=dict(model=REV,loader="AutoModelForCausalLM.from_pretrained",dtype=str(model.dtype),
              rotary_inv_freq_dtype=str(model.model.rotary_emb.inv_freq.dtype),samples=results)
    p=RESULT/"canonical.json"
    if p.exists():assert json.loads(p.read_text())==data
    else:p.write_text(json.dumps(data,indent=2)+"\n")
    print("Hugging Face canonical BF16 from_pretrained matched both mmap parity prompts.",flush=True)
if __name__=="__main__":main()
