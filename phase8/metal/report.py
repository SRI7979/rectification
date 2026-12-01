"""Generate the Metal report and independently validate the frozen paired estimates from raw logs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(results,model,n):return [read(p) for p in sorted((results/"final"/model).glob(f"layer*-n{n}.json"))]
def check_sources(bindings):
    for name,d in bindings.items():
        p=ROOT/name
        alternates=[p,HERE/"measurement_sources"/(p.name+".src")]
        if p.parent==ROOT/"phase8/codec":alternates.append(p.parent/"stage1_sources"/(p.name+".src"))
        assert any(x.is_file() and sha(x)==d for x in alternates),(name,d)
def intervals(diff):
    ix=np.random.default_rng(81721).integers(len(diff),size=(20000,len(diff)))
    return float(np.quantile(np.median(diff[ix],axis=1),.95))

def verify(results):
    final=read(ROOT/"phase8/design/metal-final.json")
    design=ROOT/"phase8/design";release=read(design/"confirm-lock.json")
    for m in ("olmoe","granite"):
        path=design/"methods"/(m+".json")
        assert release["inputs"][m]["methods_sha256"]==sha(path)
        methods=read(path)
        assert final[m]=={role:methods[release["roles"][m][role]] for role in ("primary","finalist","ordinary")}
        dev=sorted((ROOT/"phase8/codec/results/baselines"/m).glob("batch*.json"))
        ref_rows=[r for f in dev for r in read(f)["arms"]["bf16_grouped"]]
        assert len(ref_rows)==12
        counts=np.asarray([r["layers"]["messages"] for r in ref_rows],dtype=np.int64).sum(0)
        for n in (8,96,1024):
            layer=rows(results,m,n);a=read(results/"final"/m/f"aggregate-n{n}.json")
            assert len(layer)==len(final[m]["finalist"])
            assert np.array_equal(counts,np.asarray(a["counts"]))
            wt=counts.astype(np.float64);wt/=wt.sum()
            assert np.array_equal(wt,np.asarray(a["weights"]))
            for i,r in enumerate(layer):
                identity=r["identity"];assert identity["final_lock"]==sha(ROOT/"phase8/design/metal-final.json")
                check_sources(identity["source"])
                assert identity["specs"]=={k:v[i] for k,v in final[m].items()}
                assert all(x["qualified"] for v in r["parity"].values() for x in v)
            vals=np.array([[r["samples"][r["identity"]["aliases"][k]] for k in a["roles"]] for r in layer])
            paired=np.einsum("l,lkrm->krm",wt,vals);diff=paired[1,:,0]-paired[0,:,0]
            assert np.array_equal(paired,np.array(a["weighted_paired_us"]))
            assert intervals(diff)==a["differences"]["finalist_minus_primary"]["upper95_us"]
            assert a["passed"]==(intervals(diff)<=0)
        for n in (8,96,1024):
            r=read(results/"baseline"/m/f"layer05-n{n}.json");check_sources(r["identity"]["source"])
            for k,v in r["samples"].items():
                assert len(v)==11 and np.array_equal(np.median(v,0),r["p50"][k])
        e=read(HERE/"entropy_gate.json")[m]
        raw=[read(p) for p in sorted((results/"entropy_gate"/m).glob("layer*.json"))]
        assert len(raw)==len(final[m]["finalist"])
        for r in raw:
            assert r["check"]["exact_wire_on_gpu_operands"] and r["check"]["exact_symbols"] and r["check"]["independent_predictors_equal"]
            check_sources(r["identity"]["sources"])
        pairs=np.array([[r["samples_us"][k] for k in ("E2","fixed_width")] for r in raw])
        t=np.einsum("l,lkrm->krm",e["weights"],pairs);d=t[0,:,0]-t[1,:,0]
        assert intervals(d)==e["upper95_us"] and e["passed"]==(intervals(d)<=0)

def report(results):
    verify(results)
    lines=["# Phase 8 Metal results","","[F] Both finalists missed the preregistered M4 latency threshold at 1,024 remote token/owner pairs. Every finalist and comparator passed the byte and numerical audit across all 40 layers and three workload sizes. Granite A1 uses ordinary quantization on all layers, so the matched comparison is identical by construction. [Protocol](PROTOCOL.md) [Frozen schedules](../design/metal-final.json)","",
           "| Model | Finalist | Primary device µs | Finalist device µs | Ordinary device µs | Paired finalist − primary µs | Upper 95% µs | Finalist host µs |","|---|---|---:|---:|---:|---:|---:|---:|"]
    models=["olmoe","granite"]
    for m in models:
        a=read(results/"final"/m/"aggregate-n1024.json");v=a["weighted_p50_us"];d=a["differences"]["finalist_minus_primary"]
        lines.append(f"| {m} | {'R1' if m=='olmoe' else 'A1'} | {v[0][0]:.2f} | {v[1][0]:.2f} | {v[2][0]:.2f} | +{d['median_us']:.2f} | +{d['upper95_us']:.2f} | {v[1][1]:.2f} |")
    lines+=["","[F] Each value is the median of 31 rounds, first summing paired layer measurements with weights proportional to development BF16 remote-message counts. Each pair shares a fixed workload and randomized arm order. Hardware timestamps bracket both legs, both applicable predictors, real variable-length native records, and grouped combine. Host time brackets submission and synchronization. Other operating-system activity was possible. Uncompressed expert work, allocation, static sparse routing plans and all networking are outside the timed region. [OLMoE paired samples](results/final/olmoe/aggregate-n1024.json) [Granite paired samples](results/final/granite/aggregate-n1024.json)","",
            "## Development baselines","","[D] Median M4 device microseconds on actual layer 5 captures. The eight methods were randomized within each of eleven measured rounds. Totals for individual wire buffers, routing metadata, hashes, per-coordinate parity and host times are recorded separately for every workload. The archived BF16 expert outputs supply the gate-weighted return operands here. Full model scoring recomputes experts and downstream routes. [OLMoE records](results/baseline/olmoe/) [Granite records](results/baseline/granite/)","",
           "| Method | OLMoE 8 | OLMoE 96 | OLMoE 1,024 | Granite 8 | Granite 96 | Granite 1,024 |","|---|---:|---:|---:|---:|---:|---:|"]
    for k in ("bf16_grouped","fp8_fp8","nv4_nv4","mx4_mx4","int4_int4","fp8_ordinary4","fp8_pred4","fp8_pred_cr4"):
        v=[read(results/"baseline"/m/f"layer05-n{n}.json")["p50"][k][0] for m in models for n in (8,96,1024)]
        lines.append("| "+k+" | "+" | ".join(f"{x:.1f}" for x in v)+" |")
    lines+=["","[D] The scalar-codec CPU oracle matched every GPU return byte on identical input operands. At 1,024 Granite messages the independent FP32 shared predictor changed one transmitted byte relative to the end-to-end CPU pipeline, with no final coordinate outside tolerance on the first visit. The second q8 feedback visit exceeded final-coordinate tolerance on both models. The affected development baseline timings are descriptive. All frozen finalists avoided that mismatch. [Scalar boundary receipts](results/boundaries.json) [Audit logic](audit.py)","",
            "## Entropy and selective-prediction screens","","[D] rANS uses one byte-renormalized 32-bit stream per return. The device encodes four bits of input per symbol, computes variable record extents, prefix-sums them, packs an actual contiguous output, checks termination and decodes back to nibbles. Isolated times use the 32 real archived symbol rows per layer-5 condition expanded cyclically to the specified workloads. The fitted-parameter block has the exact physical extent and opaque synthetic metadata contents in this isolated test. [All four code streams](results/rans.json)","",
            "| Model | Predictive fixed-step E2 µs | Fixed-width predictive µs | Paired median penalty µs | Upper 95% µs |","|---|---:|---:|---:|---:|"]
    for m in models:
        e=read(HERE/"entropy_gate.json")[m]
        lines.append(f"| {m} | {e['p50_us']['E2'][0]:.2f} | {e['p50_us']['fixed_width'][0]:.2f} | +{e['median_difference_us']:.2f} | +{e['upper95_us']:.2f} |")
    lines+=["","[D] The integrated E2 gate uses real routed operands on each of 40 layers at 1,024 messages and includes dispatch, both independent shared32 predictions, the calibrated step, variable-length coding, home reconstruction and combine. Every complete GPU return byte string matched the independent C++ encoder given the GPU innovation. A preliminary diagnostic used a provisional header flag. The registered gate uses the physical scored header and remeasured all 40 layers. [Official gate](entropy_gate.json) [Diagnostic provenance](results/entropy_gate_header_diagnostic/README.md)","",
            "[D] The OLMoE finalist's tested route-only prediction path also reconstructs the owner activation, a step that its gate-weighted mean could omit. Both predictor endpoints materialize full-width outputs. Other implementations could reduce this overhead. A different fusion or collective could also change the ordinary comparison. The timing gate characterizes this implementation on one Apple M4. [Selective geometry estimates](results/screen/) [Runtime](runtime.py) [Packed kernels](wire.metal)",""]
    return "\n".join(lines)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=HERE/"results");p.add_argument("--write",type=Path)
    a=p.parse_args();out=report(a.results)
    if a.write:a.write.write_text(out)
    else:print(out)
