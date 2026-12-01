# Independent pre-confirmation review

I reviewed the Phase 3 packet path, sender histories, layer scheduler, promotion rules, freeze, samplers and both confirmation scorers. I ran independent fixtures and checked the available development records against their input plans. The review used synthetic tensors and the archived WikiText validation trace. It opened no fresh confirmation examples or outcomes and ran no pretrained model. The review found a gap in stale-result detection that has been corrected. It found no numerical or causal discrepancy in the checked paths.

## Evidence

| Check | Procedure and result |
|---|---|
| Sender ownership and local bypass | An independent NumPy dictionary implementation grouped gate-weighted BF16 slots per token and sender. It fitted each 3-bit group's slope and intercept, rounded both parameters to FP16, independently coded and decoded INT8 history with FP16 block scales, applied .75 feedback and bypassed the home rank. Five synthetic layers with two rows of unequal valid length matched the live combine bitwise for 8, 16, 32 and 64 ranks, including an interleaved 16-rank placement. Remote counts and exact serialized lengths matched at every layer. |
| Packet contents | The repository's fixtures separately passed scalar little-endian tests of 2-, 3- and 4-bit packing, independent decoding from an offset-codec packet, rotation/inversion, BF16 payloads and stored parameter precision. The zero-gain, independent-forward reset, masked-padding and quantizer parity tests passed. The archived real 16-layer development trace also gave bitwise combine parity against v1 for grouped BF16, ordinary, CR, Echo and INT8 CR. [Codec tests](test_codec.py) · [Trace replay](test_trace.py) |
| Causality | Each arm has its own hidden tensor and a fresh state. Only embeddings and immutable attention/rotary inputs are shared. The next actual decoder layer consumes that arm's previous output and reruns attention, routing and experts. The original expert method is restored in a finally block. For statically shaped runs the direction is derived from pretrained router weights. The encoder cannot see current future routes, targets or other senders' contributions. Causality across examples relies on independent batch entries and right padding. Attention cannot propagate a terminal padding token backward to a valid position. [Layer scheduler](layers.py) · [Live sender state](live.py) |
| Interleaving parity | I inspected the archived full-logit parity check on 32 development positions. It compared native and two-bit CR in layer-interleaved execution against separate sequential model calls and reported bitwise equality for all logits and router IDs. This is a saved full-model check for those two arms. The independent synthetic dispatcher check above covers other placements and codec parameters. [Parity artifact](results/layer_parity.json) · [Parity code](test_layers.py) |
| LM and task scoring | Hand-computed scalar log-sum-exp, shifted CE, accuracy and SSE agreed with the scorer on two right-padded synthetic examples of different lengths. The fixture deliberately changed padded logits, one valid downstream router ID and a padded router ID. It recovered the correct valid-route denominator and changed count, full-vocabulary logit denominator, multi-subtoken final-word score, and ARC accuracy and NLL restricted to the supplied answer tokens at the last real prompt position. |
| Development evidence | The ordered exact-token hash, arm specification, item ID, cluster, n−1 target count, 50,304-logit vocabulary denominator, 16-layer routing denominator and payload + parameters + header accounting matched in all 31 small-screen, 13 challenge, 19 expanded and 13 placement/rank files. Freeze checks each planned arm before selecting and sealing. |
| Reused artifacts | The original resume shortcut accepted any existing pathname. A different crop can retain the same example ID. The corrected resume validates the full input tag, JSON-normalized arm specification and ordered target counts. A synthetic stale tag, altered arm and wrong target count each failed independently. Freeze now checks the token hash, arm and ordered target counts again against the exact plan. [Resume implementation](layers.py) · [Freeze](confirm.py) |
| Secondary benchmarks | Both evaluators verify sealed development and cached model fingerprints, including the tokenizer vocabulary, configuration and special-token map. The two supplemental tokenizer file hashes also matched the local cache in this review. ARC-Challenge uses the last prompt token's logits over valid answer letters and excludes v1 item IDs. PG-19 samples one span per selected book. Both check unique IDs and exact sample counts. Final sampled IDs, token sequences and source hashes are saved. PG-19's pinned index and the retrieved books have different provenance: the public book object URL is unversioned, and the resulting content digest and retained token IDs identify what was actually scored. [Additional endpoints](extra.py) |

## Statistical and systems interpretation

- The primary LAMBADA family compares the selected two-bit proposal to strongest ordinary under the cap, frozen v1 and matched compact Echo. The common 12,000 paired cluster resamples recompute aggregate losses with token-count weighting. Endpoints at 0.05/6 and 1 − 0.05/6 implement the registered Bonferroni family. The BF16 noninferiority margin is log(1.02) nats per token, equivalent to a 2% perplexity ratio. The compact-Echo .01-nat margin is separate and exploratory. An interval containing zero does not establish equal quality. Repeated roles resolving to identical arm settings produce the same observations and should be reported as identity. [Protocol](PROTOCOL.md) · [Analysis](analysis.py)
- A branch may improve the matched-codec comparison by reducing an unusually weak codec's errors while remaining behind a stronger ordinary codec. The adaptive fitted-intercept challenge occurred on development. Small-screen comparisons and development intervals are selection evidence. The strongest ordinary label means the best under-cap configuration advanced through this finite search. A matched Echo baseline shares the proposal codec and the preselected .75 gain. This does not optimize all possible Echo histories, gains or codecs.
- A packet is decodable from its bytes and the preshared job configuration. The format header alone cannot identify all codebooks, basis sizes and fitted-parameter conventions. A distributed deployment must install these constants before streaming packets. Headers, actual parameter precision and code payloads are accounted in return bytes. State and diagnostic arrays are separate. The simulator shares the reconstructed vector between sender and receiver. A distributed sender would have to reconstruct it locally to update a ledger. [Encoder and decoder](codec.py) · [Compute and memory measurements](efficiency.md)
- Interleaved timings accumulate **active** CPU service times by arm. Shared initialization, warm mmap pages, fixed execution order and allocation effects prevent interpreting speed differences as independent cold forward latencies. Actual serialized byte savings describe the modeled return leg. Network framing, dispatch traffic common to all arms, transport latency and distributed throughput remain outside these observations.
- Freshness is relative to the project's prior example usage. WikiText exclusion is by pilot-overlapped articles and frozen v1 article titles. LAMBADA excludes previous IDs and normalized full-text duplicates, then checks the actual retained token tuples against the v1 manifest and this new sample before accepting a record. Book-level dependence for LAMBADA is unknown and pretrained corpus exposure is unconstrained. The 64-expert rank experiments do not extrapolate beyond one independently placed expert per rank. Sampled scorer fixtures do not certify arbitrary future model architectures, malformed packet handling or unseen extreme activation distributions.

## Repeating the repository checks

```sh
export PYTHONDONTWRITEBYTECODE=1
PY="$HOME/Library/Caches/errorledger-env/bin/python"
"$PY" phase3/test_codec.py
"$PY" phase3/test_trace.py
"$PY" phase3/temporal_test.py
```

## Post-freeze verification · 2026-11-29 11:04 EST

I independently reaggregated the completed primary and secondary core corpora after checking the completion marker against freeze SHA-256 `95d7f91753a0475368226b077f55cc8936d636b4623e03b37bef7a803389bff8`. I grouped the raw item records by their manifest cluster, represented each registered bootstrap sample by cluster multiplicities, and recomputed empirical quantiles with a separate linear-interpolation routine. The review used the frozen arm definitions and performed no model forwards or reselection.

| Corpus | Items / clusters | Targets | Distinct evaluated arms |
|---|---:|---:|---:|
| lambada | 64 / 64 | 5,220 | 13 |
| wiki | 14 / 14 | 2,674 | 13 |

The registered three-comparison LAMBADA family uses two-sided 98.333% paired intervals. Negative differences favor the two-bit proposal.

| Proposal minus comparator | ΔNLL, nats/target | Paired 95% | Simultaneous family interval |
|---|---:|---:|---:|
| Strongest ordinary under cap | -0.05981 | [-0.07719, -0.04273] | [-0.08076, -0.03857] |
| Frozen v1 | -0.01168 | [-0.03022, +0.00651] | [-0.03420, +0.01085] |
| Compact Echo | -0.00400 | [-0.01741, +0.00902] | [-0.02046, +0.01185] |

The secondary BF16 noninferiority criterion uses an upper one-sided 95% bound below log(1.02) = 0.019803 nats/target. Return cost uses actual serialized remote packets. The percentage savings denominator is the placement-matched grouped BF16 traffic on the same corpus. Ledger memory is listed per validly allocated padded position.

| Corpus | Proposal | ΔNLL vs native | Upper 95% | BF16 margin met | Return KiB/target | Savings vs grouped | State bytes/position |
|---|---:|---:|---:|---|---:|---:|---:|
| lambada | 2 bit | +0.05617 | +0.06661 | No | 60.08 | 80.95% | 14,784 |
| lambada | 3 bit | +0.02216 | +0.02977 | No | 69.89 | 77.83% | 14,784 |
| wiki | 2 bit | +0.11022 | +0.13849 | No | 59.26 | 80.92% | 14,784 |
| wiki | 3 bit | +0.03195 | +0.04291 | No | 68.90 | 77.82% | 14,784 |

All 375 checked aggregate fields, 167 marginal intervals and 243 paired endpoint rows from the two corpora agreed with the published tables within 2 × 10⁻¹¹ absolute or 10⁻¹² relative tolerance. I independently reconciled input digests, scored-token and vocabulary denominators, bytes for packed values/parameters/headers, persistent history size and logical history read/write bytes. The bootstrap shares the registered seed and resampling units by design. Raw logits were not archived, so this verifies aggregation from per-item records. [Published summaries](results/summary.csv) · [Paired comparisons](results/paired.csv)
