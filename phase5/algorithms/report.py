"""Render the Phase 5 B1/B2 research tables from machine-readable evidence."""
from base import HERE,OUT,read
from math import exp
def pretty(key):
    base={"native":"Native BF16","fitted":"Fitted ordinary","rotated":"Rotated ordinary","rotated_dual":"Rotated dual EMA",
          "shared8":"Shared rank 8","shared16":"Shared rank 16","shared32":"Shared rank 32","int8":"INT8 shared rank 32","latent":"BF16 latent","mean":"Expert mean"}
    if key in base:return base[key]
    pieces=key.split("_")
    if pieces[0] not in base:return key
    mode={"on":"always on","energy":"energy gate","random":"fit-rate random","static":"static bypass"}[pieces[1]]
    return base[pieces[0]]+", "+mode+(" + single EMA" if len(pieces)>2 else "")
def interval(d):
    return f"{d['point']:+.4f} [{d['lower']:+.4f}, {d['upper']:+.4f}]"
def render():
    freeze=read(HERE/"freeze.json");bench=read(OUT/"benchmark.json")["results"];verification=read(OUT/"verification.json");strata=read(OUT/"strata.json")
    lines=["# Phase 5 predictive coding study","",
        "[F] The study reused 48 Phase 4 fit articles and 12 development articles. The freeze bound parameters, decisions, code and development outputs before 48 new articles were sampled from the WikiText-2 raw training split. The split excludes prior article allocations and titles occurring in the historical validation and test splits. Both models saw the same underlying fresh article spans. Each model used its own tokenizer. Articles supply the independent units for the 16,000-draw paired bootstrap. All intervals below have nominal 95% coverage for individual contrasts. [Selection](freeze.json) · [Fresh article manifest](../inputs/validation.json) · [Protocol](PROTOCOL.md)",""]
    lines+=["[E] Six OLMoE and four Granite development arms reproduced all 12 historical article records exactly for NLL, top-1 count, logit SSE/max, missing expert counts and depthwise top-8 changes. The comparison includes OLMoE shared32 stateless and single-history, and the Granite mean failure. [Historical replication](results/replication.json)",""]
    for m,title in [("olmoe","OLMoE-1B-7B-0125"),("granite","Granite-3.0-1B-A400M-Base")]:
        sel=freeze["selection"][m];dev=sel["metrics"];validation=read(OUT/(m+"_validation_summary.json"));final=validation["metrics"];diff=validation["paired"]
        screen=read(OUT/(m+"_screen_summary.json"));simplified=sel["simplification"]
        lines+=["## "+title,"",f"[E] Fixed grouped development traces include {screen['rows']:,} remote messages. The entries below give mean per-message SSE divided by message energy, relative to ordinary encoding. The last column gives the fraction of messages using the energy-gated prediction. Three-level scaling, range and sample screening use sender information. The oracle retains the better of two complete encodings for each message.","",
            "| Predictor | Always on | Energy | Three-level | Group range | Sampled SSE | Two-encode oracle | Matched random | Static | Energy use |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for name in ["mean","shared32"]:
            v=screen["metrics"][name];cols=[v[p]["relative_error_ratio"] for p in ["on","energy","partial","range","sample","oracle","matched_random","static"]]
            lines+=["| "+name+" | "+" | ".join(f"{x:.3f}" for x in cols)+f" | {100*v['energy']['use_rate']:.1f}% |"]
        ratios=read(OUT/"trace_intervals.json")[m]
        bypred=[]
        for pred in ("mean","shared32"):
            x=ratios[pred+"_energy_over_matched_random"]["doc_relative"]
            bypred.append(f"{pred} {x['ratio']:.3f} [{x['lower']:.3f}, {x['upper']:.3f}]")
        lines+=["","[E] Ratios of normalized error for energy gating versus exact count-matched random masking, with paired development article intervals, were "+", ".join(bypred)+". These observations use a common, fixed grouped-BF16 trajectory. [Trace uncertainty](results/trace_intervals.json)"]
        lines+=["","[E] Lowest-energy quartile by layer, compared with ordinary reconstruction on the same messages.","",
                "| Predictor | Always-on SSE | Gated SSE | Always-on normalized SSE | Gated normalized SSE | Prediction use |","|---|---:|---:|---:|---:|---:|"]
        for name in ["mean","shared32"]:
            z=strata[m][name][0];lines+=[f"| {name} | {z['on_sse_ratio']:.3f}× | {z['energy_sse_ratio']:.3f}× | {z['on_relative_ratio']:.3f}× | {z['energy_relative_ratio']:.3f}× | {100*z['prediction_use']:.1f}% |"]
        lines+=["","[E] Full-model development outcomes. Decisions used token-weighted NLL. A shared predictor stores one set of weights per virtual rank. The development timing and RMS error of each physically reconstructed parameter set are available separately. [All reduced-precision and rank runs](results/"+m+"/dev/)","",
          "| Development method | NLL | PPL | Accuracy | Top-8 set changed | Used prediction |","|---|---:|---:|---:|---:|---:|"]
        for k,v in dev.items():
            use=f"{v['prediction_use']*100:.1f}%" if "prediction_use" in v else "—"
            lines+=[f"| {pretty(k)} | {v['nll']:.4f} | {v['perplexity']:.2f} | {v['accuracy']*100:.1f}% | {v['routing_changed']*100:.1f}% | {use} |"]
        lines+=["",f"[F] The selected reduced predictor was **{pretty(simplified) if simplified else 'none'}**. Eligible reduced variants were {', '.join(map(pretty,sel['eligible'])) or 'none'}. The shared32 group-range, three-level, and sampled-error gates each missed the 10% incremental development-trace threshold. The strength selection occupied existing bits in the same 16-byte return header.","",
              "### Independent validation","",f"[E] {final['native']['documents']} articles provide {final['native']['targets']:,} next-token targets. The top-8 measure counts token-layer positions whose expert set changed relative to native. RMSE covers all logits at scored positions. The last two columns are actual serialized return sizes and modeled BF16 dispatch volumes using observed routes.","",
              "| Method | NLL | PPL | Accuracy | Logit RMSE | Top-8 changed | Return MiB | Dispatch MiB |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for k,v in final.items():
            ret=f"{v['return_bytes']/2**20:.2f}" if 'return_bytes' in v else "—";dispatch=f"{v['dispatch_bytes']/2**20:.2f}" if 'dispatch_bytes' in v else "—"
            lines+=[f"| {pretty(k)} | {v['nll']:.4f} | {v['perplexity']:.3f} | {100*v['accuracy']:.2f}% | {v['logit_rmse']:.4f} | {100*v['routing_changed']:.2f}% | {ret} | {dispatch} |"]
        margin=read(OUT/(m+"_bf16_margin.json"))
        hit=[k for k,v in margin.items() if k!="native" and v["upper_95pct_interval_within_1p02"]]
        inc=margin["shared32_on_single"]
        threshold_text=("The paired upper bound was at or below the 1.02 target for "+", ".join(map(pretty,hit))+".") if hit else "Every compressed arm’s paired upper bound exceeded the project’s 1.02 ratio target."
        lines+=["",f"[E] The frozen shared32 single-history to native perplexity ratio was {inc['ppl_ratio_vs_native']:.3f} [{inc['low']:.3f}, {inc['high']:.3f}]. {threshold_text} This descriptive check uses paired article resampling and unadjusted intervals. [Paired BF16 ratios](results/"+m+"_bf16_margin.json)"]
        lines+=["","[E] Paired differences use candidate minus comparator. Lower NLL and higher accuracy indicate improved quality. The intervals describe variation across these articles at a single checkpoint per architecture. [All contrasts and byte counts](results/"+m+"_validation_summary.json)","",
                "| Candidate | Comparator | ΔNLL [95%] | PPL ratio [95%] | Δaccuracy fraction [95%] |","|---|---|---|---|---|"]
        pairs=[("shared32_on_single","rotated"),("shared32_on_single","rotated_dual"),("shared32_on","rotated")]
        if simplified:pairs += [(simplified,b) for b in ("shared32_on","rotated","rotated_dual")]
        pairs += [(k,b) for k in final if "_energy" in k or ("_static" in k and sel["gates"].get(k.split("_")[0],{}).get("dev_best")==k)
                  for b in [k.split("_")[0]+"_on",k.split("_")[0]+"_random",k.split("_")[0]+"_static","fitted","shared32_on","rotated_dual"] if k!=b]
        if "shared32_energy_single" in final:pairs.append(("shared32_energy_single","shared32_on_single"))
        for a,b in dict.fromkeys(pairs):
            key=a+" minus "+b
            if key in diff:
                n=diff[key]["nll"];ppl=f"{exp(n['point']):.3f} [{exp(n['lower']):.3f}, {exp(n['upper']):.3f}]"
                lines+=[f"| {pretty(a)} | {pretty(b)} | {interval(n)} | {ppl} | {interval(diff[key]['accuracy'])} |"]
        def evidence(a,b):
            n=diff[a+" minus "+b]["nll"]
            verdict="the interval favors the candidate" if n["upper"]<0 else "the interval favors the comparator" if n["lower"]>0 else "the interval includes zero"
            return f"{pretty(a)} versus {pretty(b)} had ΔNLL {interval(n)} and {verdict}."
        if m=="olmoe":
            lines+=["","[E] "+evidence("shared32_energy","shared32_on")+" The live random policy chose prediction more frequently than the energy policy. The fixed-trajectory random control above preserves exact counts through within-layer permutation."]
        else:
            if "mean_energy" in final:lines+=["","[E] "+evidence("mean_energy","mean_on")+" "+evidence("mean_energy","shared32_on")]
            if "shared32_energy_single" in final:lines+=["","[E] "+evidence("shared32_energy_single","shared32_on_single")+" This compares two shared32 returns with the same history gain, decay, storage, and packet width."]
        if simplified:lines+=["","[E] "+evidence(simplified,"shared32_on")+" "+evidence(simplified,"rotated_dual")+" Both full and INT8 rank-32 predictors use the same return format and MAC formula. Compression changes the replicated parameter budget."]
        lines+=["","### Prediction and history cost","","[D] The coefficient payload includes block scales. Eight virtual ranks replicate that payload eight times. The fit artifacts also report exact safetensors file sizes. Physical INT8 storage is decoded to BF16 in this reference and the products use FP32 coefficients. Live counts cover both independent endpoints. [Counts and accumulator precision](results/verification.json)","",
             "| Predictor | MiB per rank | MiB across 8 ranks | Full layer cold bytes |","|---|---:|---:|---:|"]
        for name,z in verification[m]["cost"].items():
            lines+=[f"| {pretty(name)} | {z['stored_weight_bytes_per_virtual_rank']/2**20:.3f} | {z['stored_weight_bytes_8_ranks']/2**20:.3f} | {z['full_layer_sequential_parameter_read_bytes']:,} |"]
        import math
        width=2048 if m=="olmoe" else 1024
        rowbytes=7*(width+2*(width//64));parameters=verification[m]["cost"]
        copies=4*(parameters["int8"]["parameter_values"]//(16 if m=="olmoe" else 24))
        lines+=["",f"[D] While this reference holds both endpoint copies, reconstructed BF16 coefficients for one INT8 layer occupy {copies/2**20:.3f} MiB in addition to the physically stored codes and scales. FP32 matrix operands, intermediate conversions and activations introduce further temporary demand. This is a component byte count, distinct from the measured device and allocator workspace."]
        threshold=math.floor(parameters["int8"]["stored_weight_bytes_8_ranks"]/(2*rowbytes))+1
        full_threshold=math.floor(parameters["shared32"]["stored_weight_bytes_8_ranks"]/rowbytes)+1
        lines+=["",f"[D] Counting persistent predictor and ledger payload across eight ranks, stateless INT8 shared32 first uses less memory than rotated dual above {threshold-1:,} padded positions. For full shared32 + one history versus rotated dual the crossover is above {full_threshold-1:,} positions. The calculation excludes installation, tensor metadata, temporary dequantization, activation buffers, and allocator overhead."]
        lines+=["","[E] Validation resource totals use each arm's own routing. The savings denominator replaces its remote returns with BF16 vectors in the same 16-byte header, retaining the same modeled dispatch. Counts can differ across methods after routes diverge. A static bypass skips its predictor in disabled layers. The no-reuse parameter count assumes each remote group reads both full bases, and each remote expert slot reads its coefficients and bias, at each endpoint. Actual HBM traffic requires profiling.","",
            "| Method | Endpoint MACs (G) | No-reuse coefficient reads (G) | Ledger B/padded position | Logical ledger traffic MiB | Use | Return saving | Combined saving |","|---|---:|---:|---:|---:|---:|---:|---:|"]
        for name,z in final.items():
            if "return_bytes" not in z:continue
            use=f"{100*z['prediction_use']:.1f}%" if "prediction_use" in z else "—"
            lines+=[f"| {pretty(name)} | {z.get('predictor_macs_two_endpoints',0)/1e9:.3f} | {z.get('unshared_parameter_values_read',0)/1e9:.3f} | {z['state_bytes_per_padded_position']:.0f} | {z['ledger_update_bytes']/2**20:.2f} | {use} | {z['return_saving']*100:.2f}% | {z['total_saving']*100:.2f}% |"]
    lines+=["","## CPU decision overhead and numerical compatibility","",
      "[E] The M4 benchmark timed a warmed, one-thread CPU reference during local model work. Full-model validation timing fields include paging, concurrent jobs and pauses that preserved Granite forward state. They are excluded from method timing comparisons. [Execution schedule](results/validation_schedule.json) The table uses batches of 96 actual development messages. The two-encode implementation retains the winning packet. These timings omit transport. The energy and two-encode columns start with an available prediction and end with a serialized result. The predictor timing includes both endpoints and emulated dispatch serialization. [Timing percentiles by batch size](results/benchmark.json)","",
      "| Model | Layer | One ordinary encode, ms | Energy + encode, ms | Two encodes + selection, ms | Independent shared32 endpoints, ms | Max home-reuse discrepancy |","|---|---:|---:|---:|---:|---:|---:|"]
    for m,layers in bench.items():
        for layer,entries in layers.items():
            a=entries[-1];vals=[a[k]['median_us']/1e3 for k in ("ordinary_encode","energy_plus_encode","minimum_of_two_sse_encodes")]
            x=a['endpoints']['shared32'];lines+=[f"| {m} | {layer} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} | {x['two_endpoints']['median_us']/1000:.3f} | {x['reuse']['max']:.2e} |"]
    lines+=["","[E] The two-endpoint CPU medians below include parameter conversion, both evaluations and serialized dispatch reconstruction. INT8 reconstructs the entire layer at each endpoint. The reported relative L2 deviation compares the stored INT8 representation after BF16 reconstruction to the original coefficients. Separate runs under different load can change timing rankings.","", "| Model | Layer | Messages | Rank 8, ms | Rank 16, ms | Full 32, ms | INT8 32, ms | BF16 latent, ms | INT8 weight relative L2 |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m,layers in bench.items():
        for layer,entries in layers.items():
            for row in (entries[0],entries[-1]):
                times=[row["endpoints"][s]["two_endpoints"]["median_us"]/1000 for s in ("shared8","shared16","shared32","int8","latent")]
                lines+=[f"| {m} | {layer} | {row['batch']} | "+" | ".join(f"{t:.3f}" for t in times)+f" | {row['parameters_relative_l2']:.4f} |"]
    lines+=["","[E] Independently batched endpoints agreed bitwise in every live adaptive arm. Reusing the home token projection across senders while keeping the original sender matmul shape produced a nonzero FP32 difference in a tested OLMoE layer. We retained matched batching in the quality run. Separate tests replay the original Phase 4 stateless and single-history combining logic on four layers of each architecture, with exact BF16 output and INT8 ledger matches. The receiver checks width, layer, mode and expected key. Tests also cover reordered packets, reserved flags and a clean forward reset.","",
        "[F] The empirical boundary is eight virtual ranks, two checkpoints, two-bit fitted return packets, and short WikiText windows. Gates selected using development are shared across the validation articles of each architecture. The compact-weight experiment used stateless prediction. Combining that parameter representation with feedback requires a separate quality test. The shared32-with-history energy decision has an always-on same-history control, while its random and static controls were studied in the stateless setting. The presented intervals are unadjusted and multiple contrasts share controls. Further work must measure real endpoint weight traffic, device compute and independent workloads before making deployment claims."]
    lines+=["","[H] Suppressing locally harmful mean predictions on low-energy Granite messages may explain part of the downstream loss change. The matched perturbation estimates and live routing effects support testing this mechanism. The study does not identify the portion mediated specifically by that message stratum."]
    checks=read(OUT/"reuse.json");worst=max(x["original_bulk_vs_fixed_tile_max"] for x in checks)
    ratios=[x["fixed_tile_reuse"]["median_us"]/x["fixed_tile_full"]["median_us"] for x in checks]
    lines+=["","[E] A separate component test gave both endpoints a fixed 32-row input-projection tile. One home projection per participating token then matched per-message projection exactly for 96 real messages at each of six layers. The largest difference against the original frozen batching was "+f"{worst:.2e}"+". Across these layers, the CPU median time ratio for reuse versus fixed-tile recomputation ranged from "+f"{min(ratios):.2f} to {max(ratios):.2f}"+". The algorithm saves redundant logical MACs, while physical tiling, dispatch and bookkeeping affect wall time. We did not advance this numerical variant to the held-out quality study. [Fixed-tile diagnostic](results/reuse.json)"]
    (HERE/"REPORT.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__":render()
