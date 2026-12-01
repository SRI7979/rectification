# WP3 · Can integer prediction eliminate endpoint mismatch at acceptable cost?

**[E] Gate — FAIL on M4 latency.** The integer predictor produced identical output bits across all tested endpoints and reduction orders. At 1,024 returns, its two endpoints took 3.30× the FP predictor’s median device time on Granite and 3.18× on OLMoE. All six timing cells failed the registered upper-bound criterion. The project retains the FP predictor. The registered early stop leaves the fresh population quality comparison and the conditional folding experiment unexecuted. [Protocol](PROTOCOL.md) · [Independent verification](results/audit.json)

### Exactness

[D] INT8 inputs, factors and latents, dyadic scales, explicit ties-to-even rounding, fixed requantization barriers and exact INT32 partial sums define a hardware-independent output bit pattern on the supported finite input domain. The strongest sum-of-absolute-products bound is 2,114,060,288 at eight routed slots, below the signed INT32 maximum. Every reordering of products **within the same accumulation stage** satisfies that bound. Input-dependent scales are local to a row. Both endpoints must receive the same effective activation/gate bits and fixed factor versions. Reassociation across rounding stages can change the function. [Proof and contract](ARITHMETIC.md) · [CPU reference](fixed.py) · [Independent Metal implementation](predict.metal)

[E] The CPU reference and the native M4 kernels agreed in **7,017,472 of 7,017,472** FP32 element comparisons across seven execution/order tests. The checks used 17 physically dispatched development rows for each of 40 calibrated model layers, plus nine adversarial rows per architecture. They include independent packet decoding versus retained owner fields, shuffled contraction and slot order, reordered/rebatched messages, real and edge activation patterns, and reversed Metal order. All actual trace outputs were finite. A deliberate one-bit fault was detected in both architectures. Separate scalar conversion checks covered all 65,280 finite BF16 patterns in 10,340,826 valid shift/round cases, plus 10,013 signed IEEE output cases. The seven comparisons reuse rows. Physical hardware coverage comprises this ARM CPU and one M4 GPU. [Per-layer results](results/exact.json) · [Test source](exact.py)

### Paired quality on historical development articles

[E] Both models received the same group-128 FP8 dispatch and unrotated fitted group-64 4-bit returns with direct q8 feedback at gain .75. The two rows compare only FP versus integer prediction. Each model ran 12 historical development windows, recomputed subsequent routing, reset feedback per forward and reproduced its archived grouped-BF16 controls. Intervals are paired article bootstrap intervals over 20,000 draws for the token-weighted loss difference. [OLMoE records](results/dev_olmoe.json) · [Granite records](results/dev_granite.json)

| Model | Targets | FP PPL | Integer PPL | Integer − FP NLL, nat/token [nominal 95% interval] | FP / integer next-token accuracy |
|---|---:|---:|---:|---:|---:|
| OLMoE | 564 | 27.9425 | 27.9816 | +0.00140 [−0.01403, +0.01966] | 41.49% / 42.02% |
| Granite | 709 | 19.8712 | 19.4935 | −0.01919 [−0.03891, −0.00025] | 44.71% / 45.42% |

[E] Both endpoints agreed throughout these development model forwards. Their task outcomes still changed when the predictor arithmetic changed. FP/integer dispatch-plus-return bytes were 145,359,807 / 145,232,481 for OLMoE and 142,371,232 / 142,407,632 for Granite. The shared format has identical per-message rates. The different totals reflect different routing. OLMoE’s development interval includes losses above the .003-nat margin. Granite’s favorable development estimate concerns these twelve windows. Neither model qualified for fresh population inference. [Paired audit](results/audit.json)

### Resident M4 prediction latency

[E] Each cell includes both endpoints from decoded dispatch fields to independent materialized full-width FP32 predictions. Each sender handles every remote message. The owner projects each distinct retained token once. The FP path uses MPS GEMMs, online expert-ID-ordered gated mixing and bias addition. The integer path includes online BF16-to-INT8 conversion, two latent requantizations, gated bias and explicit output bit construction. Neither path includes native expert compute, common packet encoding or network I/O. All weight preparation occurred offline. The device supplied command-buffer timestamps. Synchronized host times include Python launch overhead. Each cell used 7 warmups, then 31 paired randomized repeats. The upper bound is a one-sided 95% paired bootstrap bound on the median integer-minus-FP device time. The required upper bound was zero or below in **every** cell. [Raw timings, sample orders, host times and resident tensor bytes](results/latency.json) · [Timing code](bench.py)

| Model width | Remote messages | Unique owner tokens | FP device p50 / p95, µs | Integer device p50 / p95, µs | Median paired penalty, µs | 95% upper, µs | FP / integer host p50, µs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Granite 1,024 | 8 | 2 | 209.0 / 1,342.2 | 265.1 / 369.0 | +57.0 | +66.0 | 761.5 / 630.6 |
| Granite 1,024 | 96 | 20 | 101.1 / 276.0 | 184.7 / 198.6 | +84.5 | +88.0 | 313.0 / 391.1 |
| Granite 1,024 | 1,024 | 209 | 455.0 / 546.1 | 1,498.9 / 1,896.8 | +1,046.1 | +1,050.5 | 778.3 / 1,773.3 |
| OLMoE 2,048 | 8 | 2 | 62.2 / 103.0 | 116.9 / 147.9 | +54.6 | +55.8 | 342.0 / 315.9 |
| OLMoE 2,048 | 96 | 20 | 191.5 / 229.6 | 346.8 / 425.1 | +152.8 | +163.3 | 451.2 / 576.8 |
| OLMoE 2,048 | 1,024 | 212 | 909.3 / 1,158.1 | 2,892.2 / 3,639.2 | +1,988.2 | +2,000.5 | 1,241.1 / 3,196.4 |

[E] Descriptive isolated timings at 1,024 messages gave median sender/owner device times of 902/599 µs for integer versus 244/177 µs for FP on Granite, and 1,738/1,155 versus 507/355 µs on OLMoE. The resident integer tensors saved allocation. For the OLMoE sender, layer-5 factors and constants occupied 344,080 bytes with integer arithmetic versus 917,536 with the GEMM-ready FP factors. Allocated sender scratch was 73,728 versus 8,650,752 bytes. Both produced 8,388,608 output bytes. These tensor counts exclude driver allocations, per-threadgroup storage and common codec/ledger buffers. Device clocks, dispatch overhead and scheduling affect the small shapes, especially the first Granite cell. This local comparison measures the implementations at the stated shapes. [Separate endpoint samples and footprints](results/latency.json)

[E] In the descriptive FP GPU endpoint checks, different sender/owner batch layouts yielded maximum absolute differences of 1.91×10⁻⁶ on the small Granite input and 9.31×10⁻¹⁰ on the small OLMoE input. The four larger cells agreed. Exact integer arithmetic addressed that particular source of disagreement, while the integer timing failure closed its optimization branch. Effects of other architectures, GPUs or tensor-core implementations remain open. [Latency control observations](results/latency.json) · [Reproduction commands](README.md)
