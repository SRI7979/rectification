"""Verify the pinned vLLM layouts from source, without importing GPU libraries."""
import hashlib
import json
from pathlib import Path
import subprocess
import argparse
BASE="https://raw.githubusercontent.com/vllm-project/vllm/ee0da84ab9e04ac7610e28580af62c365e898389/"
CONTRACT={
"vllm/model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py":("MoEPrepareAndFinalizeNaiveDPEPModular","return a1q, a1q_scale, None, topk_ids, topk_weights","out = weight_and_reduce_impl.apply(","get_ep_group().combine(out,"),
"vllm/distributed/device_communicators/all2all.py":("class AgRsAll2AllManager","dp_metadata.get_chunk_sizes_across_dp_rank()","dist_group.all_gatherv(","dist_group.reduce_scatterv("),
"vllm/model_executor/layers/fused_moe/routed_experts.py":("class RoutedExperts","def forward_modular(","def forward_monolithic(","self.layer_name = layer_name"),
"vllm/model_executor/layers/fused_moe/modular_kernel.py":("self.prepare_finalize.finalize(","self.prepare_finalize.prepare(","self.fused_experts.finalize_weight_and_reduce_impl()"),
"vllm/v1/worker/gpu_worker.py":("class Worker(WorkerBase)","def load_model(self, *, load_dummy_weights: bool = False)","return self.model_runner.get_model()"),
"vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py":("class TopKWeightAndReduceContiguous","class TopKWeightAndReduceDelegate","ops.moe_sum("),
"vllm/engine/arg_utils.py":("--enforce-eager","--all2all-backend","--expert-placement-strategy","--worker-cls","--moe-backend","--enable-expert-parallel")}
def main():
    p=argparse.ArgumentParser();p.add_argument("--write-receipt",type=Path);a=p.parse_args()
    results={}
    for path,signatures in CONTRACT.items():
        url=BASE+path;body=subprocess.check_output(["curl","-fsSL","--retry","2",url])
        assert all(k in body.decode() for k in signatures),path
        results[path]=dict(url=url,sha256=hashlib.sha256(body).hexdigest())
    report=dict(scope="static pinned layout contract",sources=results)
    if a.write_receipt:
        with a.write_receipt.open("x") as f:json.dump(report,f,indent=2);f.write("\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
