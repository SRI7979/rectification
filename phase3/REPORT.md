# Every Bit Counts

## Causal Rectification for Efficient Low-Bit Communication in Large Language Models

On 64 previously unscored LAMBADA passages, two-bit Causal Rectification improved perplexity from **19.787 to 18.638** relative to the development-selected ordinary codec. Each used a 784-byte remote return. Realized traffic was 60.069 and 60.076 KiB per scored target respectively. The difference in mean next-token loss was **−0.05981 nats**, with a family-adjusted interval of **[−0.08076, −0.03857]**. This establishes a feedback benefit on the primary confirmation sample for the January OLMoE checkpoint at eight virtual ranks.

The same experiment leaves the quality advantage over frozen v1 and compact Echo unresolved. The new method used 28.875 MiB across a standardized 2,048 padded positions, down from 56 MiB for frozen v1 and 57.75 MiB for compact Echo. Native BF16 perplexity was 17.620. The new two-bit method remained 5.78% above it, and the three-bit method remained 2.24% above it. Neither met the registered 2% BF16 noninferiority criterion on the primary sample.

## Primary evidence

The 64 passages contained 5,220 scored next-token targets. The table reports passage perplexity and token-level accuracy; the final-word column counts exactly completed final words, including multi-token words. Actual serialized byte counts cover the expert-return leg. Native BF16 ran through the model's original entry point. Grouped BF16 supplies the distributed-placement traffic denominator.

| Method | Perplexity | Next-token accuracy | Final words | Return KiB/target | State MiB per 2,048 positions |
|---|---:|---:|---:|---:|---:|
| Native BF16 | 17.620 | 42.41% | 44/64 | — | 0 |
| Grouped BF16 | 17.610 | 42.49% | 44/64 | 315.286 | 0 |
| Frozen v1, 2-bit CR | 18.857 | 41.28% | 43/64 | 60.083 | 56 |
| 2-bit fitted ordinary | 19.787 | 41.65% | 36/64 | 60.069 | 0 |
| 2-bit rotated scalar ordinary | 19.534 | 42.09% | 42/64 | 60.053 | 0 |
| 2-bit fitted + compact Echo | 18.712 | 41.80% | 39/64 | 60.068 | 57.75 |
| 2-bit fitted + FP32 Echo | 18.744 | 41.84% | 37/64 | 60.049 | 256 |
| **2-bit fitted + CR** | **18.638** | **41.74%** | **40/64** | **60.076** | **28.875** |
| 3-bit rotated fitted ordinary | 18.436 | 41.99% | 42/64 | 69.885 | 0 |
| 3-bit rotated fitted + compact Echo | 18.013 | 42.18% | 40/64 | 69.896 | 57.75 |
| **3-bit rotated fitted + CR** | **18.014** | **42.13%** | **42/64** | **69.889** | **28.875** |

The three primary two-bit contrasts were fixed before opening any of these examples. Each interval below is a two-sided 98.333% paired item-bootstrap interval, giving a Bonferroni-adjusted family at 95%. The matched and best-under-cap ordinary roles selected the same configuration on development. The rotated ordinary control happened to score better than that ordinary selection on confirmation. CR also had lower loss than the rotated ordinary comparator, with an exploratory paired 95% interval of [−0.06398, −0.02986]. No arm was reselected.

| Two-bit CR minus comparator | ΔNLL, nats/target | Adjusted interval |
|---|---:|---:|
| Best ordinary under cap | −0.05981 | [−0.08076, −0.03857] |
| Frozen v1 CR | −0.01168 | [−0.03420, +0.01085] |
| Same-codec compact Echo | −0.00400 | [−0.02046, +0.01185] |

For compact Echo, the one-sided 95% upper bound on two-bit CR's excess loss was +0.00707 nat, inside the prespecified +0.01-nat engineering margin. This secondary analysis supports a narrower quality-with-half-the-state claim on this sample. For native BF16, the comparable upper bounds were +0.06661 nat at two bits and +0.02977 nat at three bits. Both exceed ln(1.02) = 0.01980. Projected return-traffic reductions against grouped BF16 were 80.95% and 77.83% respectively. Two-bit feedback lowered full-vocabulary logit RMSE from 0.7527 to 0.5748 and reduced changed top-eight routing sets from 44.44% to 38.94%. Next-token accuracy increased by only 0.096 percentage point (paired 95% interval −0.608 to +0.800). Final-word accuracy improved by four items; its paired interval ranged from −3.13 to +15.63 percentage points. [Analysis registration](PROTOCOL.md) · [Sealed roles and sources](results/freeze.json) · [All paired endpoints](results/paired.csv)

## What selected the method

An early trace advantage for rotation failed to transfer to the frozen affine codec. On 946 held-aside development messages, signed H32 improved relative SSE from .16564 to .14546. On the 252-target full-model screen, the same change increased ordinary NLL from 3.35905 to 3.49070. Repeating the comparison with CR and Echo gave the same direction. This motivated a stronger ordinary challenge. Fitting a slope and intercept, rounding both to FP16, and then reassigning codes produced a competitive two-bit codec without rotation. For three bits the signed H128 transform survived selection. Competing configurations shared the same packet caps and promoted methods faced a second six-window, 570-target development comparison.

The selected methods use .75 feedback and one INT8 residual row per remote token–sender pair, with FP16 state scales. The two-bit winner has a 784-byte packet with four fitted levels per 32 channels. The three-bit winner has a 912-byte packet with eight levels per 64 channels. Both reroute in subsequent layers and reset between examples' independent forwards. The selected innovation is an evaluated combination and trade-off. Affine least-squares grids, rotations, error feedback and grouped MoE returns each have close precedents. [Method and information boundary](METHOD.md) · [Quantizer ablations](QUANTIZERS.md) · [Development measurements](results/development.csv) · [Prior work and limits to novelty](PRIOR_WORK.md)

## Spatial and temporal mechanisms

Future target labels exposed substantial flexibility among legal code assignments. At one late development intervention, label-informed flips reduced NLL from 4.542 to 2.632 across 30 scored targets. The experiment measures an expensive, privileged local search. The sender-local static next-router approximation failed to improve the competitive rotated codec or its hybrid. On a weak unrotated codec, it helped on two sets of development windows but still scored far worse than strong ordinary quantization. A label-free teacher gradient also performed poorly in the tested trust regions. Changing one coordinate per eligible late-layer packet raised true teacher KL from .05065 to .31032. These outcomes separate the existence of favorable code assignments from a practical way to identify them. [Oracle, practical and hybrid results](spatial.md) · [Spatial objectives](spatial_math.md)

With physical eight-rank ownership on fixed real contributions, 90.8% of state writes had a later compensation opportunity, yet those writes carried only 39.1% of the outstanding written energy. The equal-energy count model predicted 3.29× lower accumulated RMS error; the observed ratio was 1.23×. A scale- and terminal-energy-based predictor trained on the other prefix was closer across all four rank counts. Controlled changes to delay, grouping, gain and message magnitude, and an explicit receiver ambiguity example, delimit the mechanism. Subtracting an earlier perturbation eight layers later still left logit RMSE .2497, close to .2522 without repayment. The precise cancellation identity concerns actual direct sends at unit feedback with exact state storage. It cannot bound end-to-end model error through intervening layers. [Controlled trace and live model experiments](temporal.md) · [Identities and ownership proof](temporal_math.md)

## Independent articles, rank placement and another checkpoint

Fourteen untouched WikiText test articles yielded 2,674 targets at context length 192. The two-bit matched comparison moved perplexity from 15.636 to 15.102, paired ΔNLL −0.03480 [−0.06918, −0.00146]. Its difference from frozen v1 was −0.02375 [−0.05476, +0.00293]. Importantly, a **stateless rotated ordinary control scored 14.935**, slightly ahead of CR on this corpus; CR minus that control was +0.01111 [−0.02240, +0.04258]. Compact Echo scored 15.091. CR's one-sided upper loss difference from compact Echo was +0.02459, outside the +0.01 margin. The narrower Echo noninferiority result on LAMBADA therefore did not generalize to these articles. These secondary intervals are descriptive. The small article sample limits resolution.

At three bits, WikiText matched ordinary, CR and compact Echo scored 14.291, 13.965 and 14.035 respectively, against native 13.525. CR minus matched ordinary was −0.02312 [−0.04255, −0.01038]. The corresponding effect on LAMBADA was −0.02314 [−0.03580, −0.01114]. The WikiText one-sided excess-loss upper bound against BF16 was +0.04291, above the 2% quality criterion. Only the two-bit family exceeded 80% realized return-traffic savings relative to grouped BF16.

Development rank tests kept the same pretrained model, allowed routing to change and used the same 252 scored targets. The two-bit CR loss advantage over codec-matched ordinary was .1168 nat at 8 ranks, .0980 at 16 contiguous ranks, .1436 at 16 interleaved ranks, .0787 at 32 ranks and .0308 at 64 ranks. Placement and layerwise message scales matter alongside the number of states. These four short windows are exploratory. Each 64-rank placement has one expert per rank.

The September OLMoE checkpoint reused the January development-selected configurations and equivalent token IDs. On 252 development targets, two-bit ordinary, frozen v1 CR and the new CR scored 32.173, 28.633 and 29.118 perplexity. The new feedback benefited the matched codec (paired ΔNLL −0.09978), while frozen v1 had the better point estimate. Three-bit CR scored 26.842 against native 26.438; its one-sided excess-loss bound +0.02871 exceeded ln(1.02). The two checkpoints share architecture and pretraining lineage. This transfer run used new weights and previously studied validation text. [Checkpoint verification and transfer](transfer.md) · [Fresh article and passage audit](results/split_audit.json) · [Core measurement tables](results/TABLES.md)

## Books and reasoning questions

At 256-token context, 12 fresh PG-19 books supplied 3,060 scored targets. Native BF16, two-bit ordinary, frozen v1, compact Echo and the new CR scored 14.370, 15.968, 15.604, 15.421 and 15.296 perplexity. The paired 95% interval for two-bit CR minus matched ordinary was [−0.06503, −0.01942] nats. Three-bit ordinary and CR scored 14.793 and 14.700, with an interval spanning zero [−0.02159, +0.00906]. This transfer result concerns short passages sampled within distinct books.

On 48 fresh zero-shot ARC-Challenge questions, native BF16 and frozen v1 each answered 34 correctly. Two-bit matched ordinary answered 31, CR answered 33 and compact Echo answered 28. The paired CR advantage over matched ordinary was +4.17 percentage points [−10.42, +18.75]. At three bits, matched ordinary answered 33 and CR answered 30, a difference of −6.25 points [−20.83, +8.33]. Restricted-choice NLL was .908 versus .891 for two-bit ordinary and CR, with a paired difference of −.0167 [−.1787, +.1434]. These data establish no reasoning-accuracy gain. Across the four confirmation sets, 138 input records contributed 14,054 next-token targets, including 3,100 ARC prompt targets; the question endpoint uses the allowed answer letters. [Transfer metrics](results/extra.csv) · [Paired book and question estimates](results/extra_paired.csv)

## Computation and trade-offs

LAMBADA two-bit CR serialized exactly 321,121,696 return bytes across 409,594 sends. Of those, 104,856,064 were group parameters and 6,553,504 were headers. Grouped BF16 used 1,685,290,864 bytes across 409,847 sends. Realized send counts differ because later layers route the perturbed stream. The simulated ledger performed 1,730,125,056 logical state read/write bytes for CR and 3,459,819,264 for compact Echo. Neither changes dispatch bytes. A distributed temporal sender must reconstruct its transmitted values as well as the receiver, which the centralized quality simulator computes once.

On one M4 CPU thread, encoding 110 two-bit fitted returns took 1.705 ms, receiver decoding .319 ms and reconstructing retained codes at the sender .156 ms. The v1 affine comparator took .573/.224/.120 ms in the same microbenchmark. The fitted two-bit encoder's separately measured transient peaks were 3.63 MiB of PyTorch allocations and .22 MiB of Python/NumPy allocations. Three-bit signed-H128 fitting took 2.568/2.217/.228 ms with the archived serializer. Byte-identical specialized three-bit packing improved isolated CPU times for the related fitted-codebook benchmark. Accelerator fusion and transport remain unmeasured.

Over the LAMBADA batches, the selected two-bit arm accumulated 167.5 active CPU forward seconds (including 2.63 s encoding, .79 s receiver decoding and 1.80 s in timed state operations). Grouped BF16 accumulated 159.0 s. Interleaved arm execution changes weight-page residency and gives different arms different cold-read exposure. Neither these measurements nor the byte ratios estimate real network speedup. [All actual codec timings and workspace measurements](efficiency.md) · [Persistent bytes, traffic and CPU timing by arm](results/summary.csv)

![Quality versus serialized return traffic, colored by persistent state](results/pareto.png)

The gray segments join the lower envelope of observed quality and return traffic, disregarding state in that projection. Point color gives allocated state per padded position. Coincident arms share the same coordinates within plotting resolution. The broader [development plot](results/dev_pareto.png) includes lower-budget and rejected configurations.

## Evidence and reproducibility

The primary checkpoint was allenai/OLMoE-1B-7B-0125 at revision `9b0c1aa87e34a20052389dce1f0cf01da783f654`, loaded from the existing BF16 cache. All model runs used the local 16-GiB Apple M4 CPU. The September checkpoint added a separate verified BF16 cache. No paid compute or distributed network was used.

A read-only archive and 253-file manifest preserve every prior project file. Independent reaggregation reproduced v1's frozen tables and intervals. For Phase 3, packet tests checked codes, header lengths, numeric parameter precision, transforms, reset behavior and sender indexing. A separate implementation matched the new dispatcher bitwise on a four-placement fixture; real captured expert slots reproduced v1 combines through all 16 layers. The CPU layer scheduler reproduced every logit and top-eight ID from the original model entry point on native and CR development forwards.

The November 29 freeze at 15:06:01 UTC bound the algorithms, packet budgets, code and development evidence before confirmation sampling. A split audit reconstructed article membership from raw offsets and verified all saved WikiText token IDs. The 14 Phase 3 articles share none with the 15 pilot or 32 v1 articles. The new LAMBADA and ARC inputs share no previous project IDs or retained token sequences with their v1 counterparts. Pretraining exposure is unknown. English LAMBADA book identifiers were unavailable for higher-level resampling. Multiple passages from one book could reduce effective precision. A second, independently implemented bootstrap reproduced the core NLL estimates, family adjustment, noninferiority checks and traffic accounting. [Baseline archive](baseline.zip) · [Split audit](results/split_audit.json) · [Independent review](REVIEW.md) · [Reproduction commands](README.md)

## Decisions for the next phase

1. Keep two-bit slope/intercept coding with compact CR as the reference candidate. Keep compact Echo and the stateless rotated scalar codec alongside it. The strongest evidence is for feedback versus same-codec ordinary. Quality superiority over competing compensation requires a larger independent comparison; a new study should power its sample at the article or book level for a prespecified .01-nat difference.
2. For the 3-bit BF16 target, improve the codec and independently test the existing 2% margin. Increasing the sample size can resolve an uncertain estimate, but it cannot remove a genuine quality gap. Record both task accuracy and NLL.
3. Prioritize finite-depth residual-energy prediction if pursuing new algorithms. Its present predictor uses the realized future visit schedule retrospectively. A deployable version would need a sender-local forecast calibrated across models, with a stateless ordinary control at the same realized bytes. The tested router projection, decay and 34-byte sketch do not warrant expanding the current candidate.
4. Before any distributed performance claim, benchmark a fused encoder, local reconstruction and state update against grouped BF16 and compact Echo on the same messages. Measure link bytes, exposed latency, memory traffic and end-to-end throughput separately. A no-cost GPU allocation or an approved compute budget would be appropriate for that subsequent stage. This study purchased no compute.

The method currently has a defensible quality-per-return-byte result and a lower persistent-state comparison. Architectural novelty, superiority across MoE families, near-BF16 quality under the registered margin, and end-to-end distributed speed remain open. [Negative results and untested extensions](NEGATIVE_RESULTS.md) · [Prior-work comparison](PRIOR_WORK.md)
