"""Paired secondary estimates for 32 independently sampled articles on Granite."""
import math
import hashlib
import json
from dataclasses import asdict
import numpy as np
from environment4 import HERE4,read,save,filehash
from granite_prepare import RESULT as OUT
from wire4 import Arm4,parts4

def check_trace(folder,arm,batch,native):
    trace=folder/"routes"/(arm.key+".npz")
    assert filehash(trace)==batch["trace_sha256"]
    with np.load(trace) as t, np.load(folder/"routes"/(native.key+".npz")) as base:
        ids=t["ids"]; ref=base["ids"]; mask=t["mask"];bs,width=mask.shape
        assert ids.shape==(24,bs,width,8) and ids.min()>=0 and ids.max()<32
        assert np.array_equal(base["mask"],mask)
        assert np.all(np.diff(np.sort(ids,axis=-1).astype(int),axis=-1)>0)
        if arm.method=="native":
            # BF16 storage is exposed as raw 16-bit words; gates are nonnegative and normalized after rounding.
            gates=(t["gate_bf16"].astype(np.uint32)<<16).view(np.float32)
            assert np.all(gates>=0) and np.max(np.abs(gates.sum(-1)-1))<.005
        for j,r in enumerate(batch["items"]):
            n=r["tokens"]+1
            assert mask[j,:n].all() and not mask[j,n:].any()
            actual=ids[:,j,:n];standard=ref[:,j,:n]
            changed=np.any(np.sort(actual,axis=-1)!=np.sort(standard,axis=-1),axis=-1)
            assert np.array_equal(changed.sum(1),r["layer_changed"])
            if arm.method=="native":continue
            sender=actual//4;home=(j*width+np.arange(n))%8
            slots=(sender!=home[None,:,None]).sum()
            remote=sum(np.sum(np.any(sender==rank,axis=-1)&(home!=rank)[None,:]) for rank in range(8))
            local=np.any(sender==home[None,:,None],axis=-1).sum()
            assert remote==r["cost"]["remote"] and local==r["cost"]["local"]
            assert remote*2064+slots*3==r["cost"]["base_dispatch"]

def summary():
    plan=read(OUT/"transfer_plan.json");rng=np.random.default_rng(41022)
    docs=plan["docs"];index=rng.integers(len(docs),size=(16000,len(docs)))
    roles={k:Arm4(**v) for k,v in plan["roles"].items()}
    tables={};vectors={}
    def vector(recs,key):return np.array([r[key] for r in recs],dtype=np.float64)
    def pci(v):return [float(k) for k in np.quantile(v,[.025,.975])]
    def rate(v,d):return float(v.sum()/d.sum())
    def bootstrap(v,d):return v[index].sum(1)/d[index].sum(1)
    for role,arm in roles.items():
        results=[read(OUT/"transfer"/f"batch{j:02d}"/(arm.key+".json")) for j in range((len(docs)+7)//8)]
        for j,batch in enumerate(results):
            h=hashlib.sha256(json.dumps(docs[j*8:(j+1)*8],sort_keys=True).encode()).hexdigest()
            assert batch["input_sha256"]==h and batch["arm"]==asdict(arm)
            check_trace(OUT/"transfer"/f"batch{j:02d}",arm,batch,roles["native"])
        recs=[r for batch in results for r in batch["items"]]
        for r in recs:
            assert r["route_total"]==24*(r["tokens"]+1) and r["layer_changed"][0]==0
            assert r["n_logits"]==49152*r["tokens"] and 0<=r["correct"]<=r["tokens"]
            if r["cost"]:assert r["cost"]["encoded_bytes"]==sum(r["cost"][k] for k in ("payload","scales","header"))
            if arm.method=="native":assert r["changed"]==0 and r["logit_sse"]==0

        assert [(x["id"],x["cluster"],len(x["ids"])-1) for x in docs]==[(r["id"],r["cluster"],r["tokens"]) for r in recs]
        n=vector(recs,"tokens");ll=vector(recs,"nll_sum");ac=vector(recs,"correct");se=vector(recs,"logit_sse")
        L=vector(recs,"n_logits");chg=vector(recs,"changed");route=vector(recs,"route_total")
        costs={k:sum(r["cost"][k] for r in recs) for k in recs[0]["cost"]}
        remote=costs.get("remote",0);wire=costs.get("encoded_bytes",0)
        if arm.method!="native":
            assert wire==remote*sum(parts4(arm,1024))
        stored=[b["state_bytes"]/b["padded_positions"] for b in results]
        names={"mean":24*32*1024*2,"shared32":24*(2*1024*32+32*32*32+32*1024)*2}
        bll=bootstrap(ll,n);bac=bootstrap(ac,n)
        slots=(costs.get("base_dispatch",0)-remote*2064)/3
        assert slots==int(slots)
        # Current implementation computes input/output contractions once per remote sender
        # key at each endpoint. These counts include gated intercepts/latent sums.
        w=1024;rank=32
        pmacs={"mean":slots*w,"shared32":remote*2*w*rank+slots*(rank*rank+rank+w)}.get(arm.prediction,0)
        weight_reads={"mean":slots*w,"shared32":remote*2*w*rank+slots*(rank*rank+w)}.get(arm.prediction,0)*2
        table=dict(tokens=int(n.sum()),nll=rate(ll,n),nll95=pci(bll),ppl=math.exp(rate(ll,n)),
            ppl95=pci(np.exp(bll)),accuracy=rate(ac,n),acc95=pci(bac),logit_rmse=math.sqrt(rate(se,L)),
            logit_rmse95=pci(np.sqrt(bootstrap(se,L))),route_change=rate(chg,route),missing_expert_fraction=rate(vector(recs,"missing_experts"),8*route),route95=pci(bootstrap(chg,route)),
            legacy_2bit_role=arm.bits==2,wire_bytes=int(wire),packets=int(remote),packet_bytes=sum(parts4(arm,1024)) if remote else None,
            return_savings=1-wire/(remote*2064) if remote else None,
            combined_bytes_modeled=int(wire+costs.get("base_dispatch",0)),
            combined_savings_vs_same_route_bf16=(1-(wire+costs["base_dispatch"])/(remote*2064+costs["base_dispatch"])) if remote else None,
            dispatch_bytes_modeled=int(costs.get("base_dispatch",0)),remote_expert_slots=int(slots),
            predictor_macs_per_endpoint=int(pmacs),predictor_bf16_weight_bytes_per_endpoint_without_reuse=int(weight_reads),
            recon_endpoint_sse=costs.get("endpoint_disagreement_sse",0),
            state_peak_bytes_per_padded_position=max(stored),predictor_bytes_per_rank=names.get(arm.prediction,0),conditional_table_bytes=24*(16 if arm.mean==2 else 4)*2 if arm.mean else 0,
            state_rw_bytes=int(costs.get("state_traffic",0)),cap_repack_lower_bytes=int(costs.get("repack_lower_bytes",0)),
            observed_compaction_workspace_peak=max(r["cap_repack_peak_bytes"] for r in recs),
            seconds=sum(x["active_host_seconds"] for x in results),encoder_s=costs.get("encoder_s",0),
            decoder_s=costs.get("decoder_s",0),prediction_s=costs.get("prediction_s",0),
            stored_s=sum(x["store_seconds"] for x in results))
        assert table["recon_endpoint_sse"]==0
        vectors[role]=(table["nll"],table["accuracy"],bll,bac);tables[role]=table
    comparisons={}
    for a in roles:
        for b in ("ordinary","single","dual","dual_unpredicted","fitted","stateless_rotation","grouped","native"):
            if b not in roles:continue
            ll,acc,bs,ba=vectors[a];l2,a2,s2,b2=vectors[b]
            comparisons[f"{a} minus {b}"]=dict(nll=ll-l2,paired95=pci(bs-s2),nll_upper95=float(np.quantile(bs-s2,.95)),
                    accuracy=acc-a2,paired_accuracy95=pci(ba-b2),relative_ppl=math.exp(ll-l2)-1)
    save(OUT/"summary.json",dict(analysis="secondary",seed=41022,resamples=16000,input_sha256=filehash(OUT/"transfer_plan.json"),
                                 unique_articles=len(docs),roles=tables,paired=comparisons))
    return roles,tables,comparisons

def report():
    roles,t,c=summary()
    p=t["primary"];nc=c["primary minus native"]
    d=read(OUT/"checkpoint.json");par=read(OUT/"parity.json")
    originals=sum(x["fp32_bytes"] for x in d["files"].values() if "fp32_bytes" in x)
    replicas=sum(x["bf16_bytes"] for x in d["files"].values() if "bf16_bytes" in x)
    probe=read(OUT/"probe.json"); layers=probe["layers"]; pm=probe["metrics"]
    energy=np.array([sum(x["energy"]) for x in layers]); two=list(np.argsort(energy)[-2:][::-1])
    median={k:float(np.median([sum(x[k]["coded"])/sum(x["ordinary"]) for x in layers])) for k in ("mean","shared32")}
    mr={k:float(np.median([1-sum(x[k]["residual"])/sum(x["centered"]) for x in layers])) for k in ("mean","shared32")}
    near="satisfied" if nc["nll_upper95"]<math.log(1.02) else "exceeded"
    lines=["# Every Bit Counts · Granite-1B transfer",
      f"[E] The frozen OLMoE primary scored {p['nll']:.4f} nat per Granite token on 32 fresh WikiText articles ({p['tokens']:,} targets). Its NLL difference from native BF16 was {nc['nll']:+.4f} with a paired 95% interval [{nc['paired95'][0]:+.4f}, {nc['paired95'][1]:+.4f}]. The one-sided 95% upper excess NLL ({nc['nll_upper95']:+.4f}) {near} the prespecified log(1.02) = {math.log(1.02):.4f} margin.",
      "[F] This is a secondary transfer on passages shared with the OLMoE confirmation. The 32 independently sampled articles drive the uncertainty interval. The same articles and text go to every Granite arm. Fit articles are disjoint. Separate tokenizer vocabularies preclude an absolute cross-model NLL comparison.",
      "## Quality and resources","[E] Each distinct arm appears once. Role aliases identify coincident choices. Return totals reflect each arm’s own live routing. The return budget includes headers and scale metadata. State is the maximum observed tensor allocation per padded position. Grouped BF16 uses the same wired grouping as compression.",
      "| Frozen roles | NLL | PPL | Next-token accuracy | Logit RMSE | Top-8 set changed | Return B/packet | Total return MiB | State KiB/position | Proxy MiB/rank |",
      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for a in dict.fromkeys(roles.values()):
        aliases=[k for k,v in roles.items() if v==a];x=t[aliases[0]];packet=x["packet_bytes"] or "—"
        wire=f"{x['wire_bytes']/2**20:.2f}" if x["packet_bytes"] else "—"
        lines.append(f"| {', '.join(aliases)} | {x['nll']:.4f} | {x['ppl']:.2f} | {x['accuracy']:.2%} | {x['logit_rmse']:.4f} | {x['route_change']:.2%} | {packet} | {wire} | {x['state_peak_bytes_per_padded_position']/1024:.2f} | {x['predictor_bytes_per_rank']/2**20:.2f} |")
    if p["packets"]:
        lines+=["",f"[E] The primary serialized {p['wire_bytes']:,} return bytes across {p['packets']:,} remote sender packets. Its route-conditioned return saving was {p['return_savings']:.1%} against 2,064-byte grouped BF16 packets. Including BF16 dispatch and its route header, IDs and gates gives {p['combined_savings_vs_same_route_bf16']:.1%} modeled round-trip byte reduction. Network transport was emulated."]
    lines+=["## Primary contrasts","[E] Paired article bootstrap, 16,000 resamples. Negative loss differences favor the frozen primary. These exploratory 95% intervals have no family-wise adjustment.",
         "| Comparator | Primary minus comparator, nat/token | Paired 95% interval |","|---|---:|---:|"]
    for b in ("ordinary","single","dual","dual_unpredicted","fitted","stateless_rotation","grouped","native"):
        if b in roles:
            d=c[f"primary minus {b}"];l,u=d['paired95']
            lines.append(f"| {b} | {d['nll']:+.4f} | [{l:+.4f}, {u:+.4f}] |")
    lines+=["## What the predictor reconstructed",
        f"[E] With separately fitted parameters, 2-bit coded SSE on the same 12 development articles fell by {1-pm['mean']['grouped_sse_ratio']:.1%} for the mean and {1-pm['shared32']['grouped_sse_ratio']:.1%} for shared32. Every article improved for both proxies. Both endpoints reproduced each prediction bit for bit. Centered R² was {pm['mean']['centered_r2']:.3f} and {pm['shared32']['centered_r2']:.3f}, respectively, using a per-layer held-out mean and summing variance across layers. Layers {two[0]} and {two[1]} (zero-based) contributed {energy[two].sum()/energy.sum():.1%} of the total target energy. Median per-layer R² was {mr['mean']:.3f} and {mr['shared32']:.3f}. Median per-layer coded SSE ratios were {median['mean']:.3f} and {median['shared32']:.3f}. [All layer and article observations](granite_results/probe.json)",
        "![Target energy share and per-layer coded errors on Granite](granite_results/probe_layers.png)",
        "## Architecture and parity",
        f"[F] Pinned IBM revision `{par['model']}` uses 24 layers, width 1,024, SwiGLU width 512, 32 routed experts and top-8 gating. Each rank holds four contiguous expert IDs. There is no shared expert. Input embeddings are multiplied by 12, both layer branches by 0.22, attention scores by 1/64 and the final logits by 1/6. The 16 query heads share 8 key/value heads. RMSNorm epsilon is 10⁻⁶. Each router casts the logits to FP32, softmaxes only the selected top eight logits, then casts gates to BF16. [Pinned IBM configuration](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base/blob/{par['model']}/config.json)",
        f"[E] Publisher shards contained {originals:,} bytes in FP32 safetensors. Both original SHA-256 checks passed during deterministic nearest-even conversion into {replicas:,} bytes of BF16 safetensors used identically in every arm. Embedding and LM head are separately serialized but identical after casting. The model ties them, leaving {par['parameter_count']:,} distinct parameters. The conventional Hugging Face from_pretrained loader, memory-mapped native model and codec-disabled paths agreed bit for bit on both test prompts for LM logits and every layer’s router logits, gates and selected IDs. [Checkpoint manifest](granite_results/checkpoint.json) · [Parity evidence](granite_results/parity.json) · [Independent loader evidence](granite_results/canonical.json)",
        "[F] Gate-weighted contributions are summed in FP32 within each sender, rounded once to BF16, and recombined in FP32 and rounded to BF16. The native module instead adds sorted BF16 expert returns directly. The report independently recounts changed sets, remote sender packets and dispatch slots from saved uint8 route IDs for each forward. Native gates are preserved as raw BF16 words. The grouped BF16 row measures that arithmetic change. Every independent forward creates a new ledger. The next native layer always reads the preceding simulated reconstruction.",
        "[F] BF16 predictor parameters, when used, were estimated for this checkpoint alone from 48 separate fit articles with the OLMoE-estimated architecture and hyperparameters fixed. The scalar codebooks are the frozen Phase 3 fitted codebooks. Rotation and feedback settings transfer as selected on OLMoE. Branch MAC, temporary storage, cache/read traffic, actual encoded packet bytes and timings are distinct costs. Single-host encoder/decoder timings include Python operations and cannot establish a distributed speedup.",
        "[D] For one remote packet of width d with k routed experts, the expert-mean proxy costs approximately kd multiply-accumulates per endpoint. The shared rank-r implementation computes its input/output projections once per remote packet at each endpoint, for approximately 2dr + k(r²+r+d) multiply-accumulates including gated means and latent accumulation. Exact packet/slot counts determine the reported totals. The accompanying BF16 parameter byte counts describe fetching each required factor or expert row per packet without inter-packet reuse. Caches, casting, launch overhead and actual device bandwidth require measurement.",
        "[E] [Per-role costs, point estimates, intervals and paired contrasts](granite_results/summary.json) · [Frozen transfer roles, document IDs and token sequences](granite_results/transfer_plan.json) · [Calibration evidence](granite_results/fit.json)"]
    (HERE4/"granite_report.md").write_text("\n\n".join(lines[:5])+"\n\n"+"\n".join(lines[5:]).replace("\n##","\n\n##").replace("\n[F]","\n\n[F]").replace("\n[E]","\n\n[E]").replace("\n| Comparator","\n\n| Comparator")+"\n")
if __name__=="__main__":report()
