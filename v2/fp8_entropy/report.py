"""Generate the exploratory report from article checkpoints."""
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def decision(s):
    return "drop" if s<10 else ("marginal" if s<15 else "promising")
def main():
    table=[];ent=[];totals=[];verdict=[];cold=[];control=[]; checks=0; byte_ops=[]
    for name,d,w in [("OLMoE",16,2048),("Granite",24,1024)]:
        s=json.loads((HERE/"results"/name.lower()/"summary.json").read_text())
        for path in (HERE/"results"/name.lower()).glob("*-parity.json"):
            checks+=json.loads(path.read_text())["exact_full_packet_comparisons"]
        byte_ops.extend(v["layer"]/8 for v in s["entropy"])
        raw=s["sizes"]["raw"];sizes=s["sizes"]
        totals.append(f'{name}: {sum(raw):,} raw bytes across {sizes["messages"][0]:,} dispatch/return pairs')
        for mode,label in [("layer","Static by layer"),("group","Static by layer + group"),("packet","Per-packet")]:
            coded=sizes[mode]
            pct=[100*(1-c/r) for c,r in zip(coded,raw)]
            saved=100*(1-sum(coded)/sum(raw))
            table.append(f'| {name} | {label} | {coded[0]:,} ({pct[0]:+.2f}%) | {coded[1]:,} ({pct[1]:+.2f}%) | {saved:+.2f}% |')
            if mode!="packet":
                setup=2*d*(1 if mode=="layer" else w//128)*512*7
                # 12 different held-out articles / 12 fitted table sets
                cold.append(f'{name} {mode}: {setup:,} bytes per table installation, {100*(1-(sum(coded)+12*setup)/sum(raw)):+.2f}% saving if reinstalled for every article')
        for leg,v in zip(("dispatch","combine"),s["entropy"]):
            ent.append(f'| {name} | {leg} | '+ ' | '.join(f'{v[k]:.3f}' for k in ("byte","sign","exp","mant","layer","group"))+' |')
        best=min(("layer","group"),key=lambda k:sum(sizes[k]))
        win=100*(1-sum(sizes[best])/sum(raw))
        verdict.append(f'{name} {win:.2f}% ({best}, **{decision(win)}**)')
        control.append(f'{name} {100*(1-sum(sizes[best])/sum(sizes["raw_aligned"])):.2f}%')
    text="""# Are joint FP8 MoE packets losslessly compressible?

[E] Best observed static-table savings vs the actual joint-FP8 wire: """+"; ".join(verdict)+""". The decision rule is **drop below 10%, marginal from 10% to below 15%, promising at 15% or above**. Marginal results are future work; a promising result warrants a GPU decode-speed test.

[F] We replayed the 12 designated development articles on each pretrained model, one article per forward. Both legs used the Phase 8 FP8 codec and subsequent layers routed on its reconstructed outputs. The recorder intercepted the serialized records, including repeated sends to different owners. Per-leg byte and message counts matched the model instrumentation in every layer of every article. Static tables used the other 11 development articles for calibration in each fold. No confirmation articles were used.

| Model | Coding table | Dispatch bytes (saving) | Combine bytes (saving) | Both-leg saving |
|---|---|---:|---:|---:|
"""+"\n".join(table)+"\n\n[E] "+". ".join(totals)+""". Positive savings mean fewer bytes.

| Model | Leg | H(byte) | H(sign) | H(exponent) | H(mantissa) | H(byte given layer) | H(byte given layer, group) |
|---|---|---:|---:|---:|---:|---:|---:|
"""+"\n".join(ent)+"""

[D] Entropies are empirical bits per code, weighted by symbol counts. Sign, exponent and mantissa are separate marginal entropies of the 1/4/3 fields; their sum would discard field dependence. A channel group is a fixed contiguous set of 128 hidden coordinates. Detailed layer and group values are in each model’s summary JSON.

[F] The size model uses actual byte-rANS renormalization counts, a 4-byte terminal state and a 4-byte compressed-length field per packet. It retains every original 16-byte header, expert ID, BF16 gate and FP16 block scale verbatim, then rounds the complete coded packet up to 128 bytes. The denominator is the actual unpadded Phase 8 record. If the original records also had to be independently padded to 128 bytes, best static savings would be """+", ".join(control)+""". A fixed experiment-wide format selects the method; there are no adaptive packet mode tags. Transport-layer costs and timing are outside the estimate.

[D] Static results assume preinstalled 256-entry uint16 frequency tables, selected by layer, direction and optionally group index. For a cold eight-owner deployment, seven additional replicas per table give """+"; ".join(cold)+""". Per-packet tables instead charge a 32-byte presence bitmap and two bytes per present symbol on every packet. The frequency total is 4,096. Block scales are transmitted unchanged in every variant.

[F] The C++ sample decoder checked every recovered code, exact stream consumption and terminal state on the first packet of each layer/leg/record-width bucket in every article and mode. A separate Python framer and parser rebuilt complete original packets byte-for-byte in """+str(checks)+""" real packet/mode comparisons, covering both directions and every article and layer. It independently matched the native stream lengths. Bit identity preserves the inputs to the original dequantizer; quality preservation here is by construction, not a new perplexity measurement.

[D] Static encoding takes one table lookup, an integer quotient/remainder update and byte-renormalization per symbol. A production decoder can use a 4,096-entry inverse lookup, one multiply/add and renormalization per symbol. The reference decoder binary-searches the cumulative table. At the observed layer entropies, approximately """+f"{min(byte_ops):.2f}–{max(byte_ops):.2f}"+""" renormalization bytes per code are expected in long streams (entropy/8). The state dependency is serial within a packet; packets can run in parallel. Per-packet tables also require a histogram pass and normalization. [H] GPU throughput and whether reduced bytes repay these costs remain unmeasured.

Reproduce or resume on the study Mac with `./v2/fp8_entropy/run.sh`. Raw packet files are atomically published in `captures/MODEL/NN.npz`. Existing articles skip the forward; histogram and coded-size checkpoints resume separately under `results/`. The JSON summaries include raw byte counts, round-trip sample counts and per-layer/group entropies.
"""
    (HERE/"REPORT.md").write_text(text)
if __name__=="__main__":main()
