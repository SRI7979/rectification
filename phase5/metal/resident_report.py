"""Render completed pretrained Granite resident-MPS evidence without running the model."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
ORDER=("native","no_codec","grouped_bf16","rotated2","shared32_single")
LABEL={"native":"Native BF16","no_codec":"Instrumented BF16","grouped_bf16":"Grouped BF16",
       "rotated2":"Rotated ordinary 2-bit","shared32_single":"Shared32 + single EMA"}
ENGINE={"native":"mps","no_codec":"mps","grouped_bf16":"metal","rotated2":"metal","shared32_single":"metal"}
MIB=2**20

def pct(x,y):
    return 100*(x/y-1)

def relative(x):
    return f"{abs(x):.1f}% "+("higher" if x>=0 else "lower")

def quantile(x,p):
    s=sorted(x)
    if not s:raise ValueError("Missing timing samples")
    i=(len(s)-1)*p;a=math.floor(i);b=math.ceil(i)
    return s[a]+(s[b]-s[a])*(i-a)

def table(head,rows):
    def row(xs):return "| "+" | ".join(map(str,xs))+" |"
    return "\n".join([row(head),row(["---"]*len(head)),*[row(x) for x in rows]])

def exact(z,reference):
    return z["vs_native" if reference=="native" else "vs_same_MPS_model_CPU_codec"]

def validate(d):
    if d.get("job")!="run" or d.get("passed") is not True:
        raise ValueError("A passing pretrained resident-granite run is required")
    docs=d["documents"]
    if d["layers"]!=24 or len(docs)!=2 or len({x["document"] for x in docs})!=2:
        raise ValueError("Expected two distinct development documents and the full 24-layer model")
    if not d["cpu_head_tied"] or not d["head_tied_during_inference"]:
        raise ValueError("Expected tied embedding and output weights during inference")
    workloads=set()
    for x in docs:
        if set(x["timing"])!=set(ORDER):raise ValueError("Incomplete timing arms")
        n=len(x["input_ids"])
        assert n==len(x["next_token_targets"])
        for key in ORDER:
            q=x["timing"][key];s=q["samples"]
            gen=len(s[0]["generated"])
            workloads.add((n,gen,len(q["warmup"]),len(s)))
            assert gen>=2 and all(len(t["generated"])==gen and len(t["itl_ms"])==gen-1 for t in s)
            for b,seq in (("end_to_end_ms",[t["total_ms"] for t in s]),("ttft_ms",[t["ttft_ms"] for t in s]),
                          ("itl_ms",[i for t in s for i in t["itl_ms"]])):
                assert min(seq)>0
                for tag,p in (("p50",.5),("p95",.95)):
                    assert math.isclose(q[b+"_"+tag],quantile(seq,p),rel_tol=1e-10,abs_tol=1e-9)
            assert math.isclose(q["generated_tokens_per_second"],gen*1000/q["end_to_end_ms_p50"],rel_tol=1e-10)
        for name,ref in (("no_codec/mps","native"),("grouped_bf16/metal","cpu")):
            z=exact(x["numerical"][name],ref)
            assert z["max_abs"]==0 and z["changed_routes"]==0
    if len(workloads)!=1:raise ValueError("Workloads or repetition counts differ across arms")
    return workloads.pop()

def render(d,input_sha):
    L,G,warm,reps=validate(d);docs=d["documents"]
    rows=[];cal=[];staging=[];model=[];memory=[];comparison={k:[] for k in ("rotated2","shared32_single")}
    for j,doc in enumerate(docs,1):
        tm=doc["timing"];q=doc["numerical"];native=q["native/mps"]
        for arm in ORDER:
            run=tm[arm];s=run["samples"];label=LABEL[arm]
            a=run["ttft_ms_p50"];b=run["itl_ms_p50"];c=run["end_to_end_ms_p50"]
            rates=[1000*G/v["total_ms"] for v in s]
            rows.append([j,label,f"{a:.1f} / {run['ttft_ms_p95']:.1f}",f"{b:.1f} / {run['itl_ms_p95']:.1f}",
                         f"{c:.1f} / {run['end_to_end_ms_p95']:.1f}",f"{1000*L/a:.2f} / {1000/b:.2f}",
                         f"{run['generated_tokens_per_second']:.2f} [{quantile(rates,.05):.2f}, {quantile(rates,.95):.2f}]"])
            if arm in comparison:comparison[arm].append(relative(pct(c,tm["grouped_bf16"]["end_to_end_ms_p50"])))
            z=q[f"{arm}/{ENGINE[arm]}"];ref=exact(z,"native")
            own=z.get("vs_same_MPS_model_CPU_codec")
            same=sum(a==b for a,b in zip(z["generated"],native["generated"]))
            cal.append([j,label,f"{z['nll']:.3f}",f"{z['correct']}/{L}",f"{ref['logit_rmse']:.4f}",
                        f"{100*ref['changed_routes']/ref['routing_decisions']:.1f}%",f"{same}/{G}",
                        f"{own['logit_rmse']:.4g}" if own else "—"])
            def sample(f):return median(f(v) for v in s)
            def copied(*keys):return sample(lambda v:sum(v["explicit_copy_bytes"].get(k,0) for k in keys))/MIB
            h=copied("MPS_to_host_gate_weighted_expert_vectors","MPS_to_host_slot_order","MPS_to_host_gate_weights","MPS_to_host_predictor_inputs")
            staging.append([j,label,f"{h:.3f}",f"{copied('host_to_Metal_shared_buffer'):.3f}",
                            f"{copied('Metal_shared_buffer_to_host'):.3f}",f"{copied('host_to_MPS_combined_outputs'):.3f}"])
            if arm in ("grouped_bf16","rotated2","shared32_single"):
                model.append([j,label,f"{sample(lambda v:v['return_payload_bytes'])/1024:,.1f}",
                             f"{sample(lambda v:v['modeled_dispatch_bytes'])/1024:,.1f}",
                             f"{sample(lambda v:v['Metal_codec_device_us'])/1000:.2f}"])
    for arm in ORDER:
        ss=[s for d0 in docs for s in d0["timing"][arm]["samples"]]
        memory.append([LABEL[arm],f"{max(x['sampled_max_torch_mps_bytes'] for x in ss)/MIB:,.1f}",
                       f"{max(x['sampled_max_driver_bytes'] for x in ss)/MIB:,.1f}"])
    transfer_extra=d["bytes_immediately_after_transfer"]-d["parameter_bytes"]
    aliases=("The device transfer preserved the embedding and output-head alias." if d["head_tied_immediately_after_transfer"] else
             f"The device transfer temporarily duplicated {transfer_extra/MIB:,.1f} MiB of parameter storage. The harness retied the head before inference.")
    per_doc_ctl=[[s["explicit_copy_bytes"].get("MPS_router_to_host_count_values_logical",0)
                   for a in ORDER for s in x["timing"][a]["samples"]] for x in docs]
    ctrl=", ".join(f"{median(v)/1024:g} KiB" for v in per_doc_ctl)
    text=[
       "# Granite inference with a resident M4 GPU model",
       f"[E] Relative to grouped BF16, median request latency for shared32 with a single EMA was {comparison['shared32_single'][0]} on the first prompt and {comparison['shared32_single'][1]} on the second. Rotated ordinary 2-bit latency was {comparison['rotated2'][0]} and {comparison['rotated2'][1]}, respectively. These are synchronized measurements on one Apple M4 with explicit host staging.",
       f"[F] The pretrained Granite model ran on MPS with BF16 parameters, automatic CPU operator fallback disabled, live routing in all 24 layers and a resident KV cache. One request supplied {L} prompt tokens and generated {G} tokens greedily. Prompt 1 is `{docs[0]['document']}`. Prompt 2 is `{docs[1]['document']}`. Both come from the published Phase 4 development set.",
       "## Synchronized latency and throughput",
       f"[F] Each arm ran {warm} warmups and {reps} measured repetitions per prompt, in the table’s fixed arm order. TTFT covers prefill through greedy selection of the first token. ITL pools the {G-1} cached decode steps from each repetition. Request time covers prefill through the final token. Prefill and decode rates use median TTFT and ITL. Whole-request throughput divides generated tokens by median request time. Brackets show the 5th and 95th percentiles of per-request throughput across repeats. These tail estimates carry substantial sampling uncertainty.",
       table(["Prompt","Method","TTFT p50 / p95 (ms)","ITL p50 / p95 (ms)","Request p50 / p95 (ms)","Prefill / decode tok/s","Generated tok/s [p05, p95]"],rows),
       "## Numerical checks",
       "[E] On both prompts, instrumented BF16 matched native MPS prefill logits and top-eight expert sets. Grouped BF16 with Metal returns matched the same MPS model with a CPU return implementation. The last column compares each Metal return path with its own CPU implementation on the same MPS body. Greedy agreement counts matching token positions after each method feeds back its own choices.",
       table(["Prompt","Method","NLL (nat/token)","Correct targets","Logit RMSE vs native","Changed top-8 sets","Greedy matches vs native","Logit RMSE vs own CPU codec"],cal),
       "## Staging and return volume",
       f"[F] The table shows median explicit copy sizes in MiB per complete request. MPS-to-host includes the gate-weighted expert vectors, slot order, gate weights and predictive input where used. The native router also materialized {ctrl} of logical host-side expert counts per request on prompts 1 and 2. The shared-memory buffer interface counts actual program copies. Cache behavior and physical memory traffic require separate hardware measurements.",
       table(["Prompt","Method","MPS → host","Host → Metal buffers","Metal buffers → host","Host → MPS"],staging),
       "[E] Return KiB counts serialized records created on the device. Dispatch KiB uses the BF16 dispatch protocol and observed routing. Codec device time sums the timed Metal return-path command buffers across all layers and generation steps. Neither byte column measures traffic over a physical network.",
       table(["Prompt","Metal return method","Return KiB","Modeled dispatch KiB","Codec device ms"],model),
       "## Sampled memory and scope",
       f"[E] The model held {d['parameter_bytes']/MIB:,.1f} MiB of unique parameter storage during inference. {aliases} The following values are the largest sampled counters across measured repetitions and both prompts. PyTorch MPS and driver allocation counters have different scopes and overlap. Sampling at trial entry and after token steps gives lower bounds on their peaks.",
       table(["Method","Torch MPS MiB","Driver MiB"],memory),
       "[F] Fixed order, two reused development texts and single-device CPU staging limit the conclusions about serving performance and general language quality. Distributed speedups require separate physical multi-GPU runs.",
       f"[Raw samples and per-prompt tokens](../metal/resident-granite-run.json) · [Runner and reproduction](../metal/resident-granite.md) · [Report generator](../metal/resident_report.py). Input SHA-256 `{input_sha}`."
    ]
    return "\n\n".join(text)+"\n"

def main():
    a=argparse.ArgumentParser();a.add_argument("--input",type=Path,default=HERE/"resident-granite-run.json")
    a.add_argument("--output",type=Path,default=HERE.parent/"results/RESIDENT.md");v=a.parse_args()
    if not v.input.is_file():raise SystemExit("Waiting for the pretrained resident Granite result")
    b=v.input.read_bytes()
    try:body=render(json.loads(b),hashlib.sha256(b).hexdigest())
    except ValueError as e:raise SystemExit(str(e))
    v.output.parent.mkdir(parents=True,exist_ok=True);tmp=v.output.with_suffix(".md.tmp");tmp.write_text(body);tmp.replace(v.output)
    print(v.output)

if __name__=="__main__":main()
