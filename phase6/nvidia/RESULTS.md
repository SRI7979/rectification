# Local tests of distributed paths

[E] Independent CPU processes exchanged actual BF16 dispatch and packed return buffers through Gloo on one Mac. Each process owned separate expert output shards and predictor parameters. A third process compared sorted record identities, headers, encoded contents, decoded signals, and combined BF16 outputs with the sealed dense reference. A second pass reset all ledgers and reversed ordering. These tests used archived routing from real pretrained models. Full-model quality and live rerouting have separate experiments.

| Architecture | CPU processes | Tokens × layers | Returns per pass per candidate | Records checked across 21 arms/controls and 2 passes | Eligible |
|---|---:|---:|---:|---:|---:|
| OLMoE, d=2,048 | 2 | 12 × 4 | 48 | 2,016 | 20/21 |
| OLMoE, d=2,048 | 4 | 3 × 4 | 35 | 1,470 | 21/21 |
| OLMoE, d=2,048 | 8 | 3 × 2 | 31 | 1,302 | 20/21 |
| Granite, d=1,024 | 2 | 8 × 4 | 32 | 1,344 | 21/21 |

[E] Grouped BF16 and the uncompressed FP32 transport control matched the grouped oracle exactly. Both frozen high-rate primaries passed all four of these rank checks. The two-rank OLMoE three-bit symmetric single-history arm crossed a scale rounding threshold. The eight-rank rotated fitted three-bit single-history arm propagated a changed q8 history across a revisit. The original rank gates rejected these cases. Reproducing the original per-expert predictor arithmetic inside each rank subsequently recovered both packet sequences. The separate correction has no throughput evidence. [Two ranks](full_gloo2.json) · [Four ranks](full_gloo4.json) · [Eight ranks](full_gloo8.json) · [Granite](full_gloogranite.json) · [Numerical diagnosis and corrected Gloo retests](DIAGNOSIS.md)

[F] The return capture has 16 bytes of header per group. The variable routing payload starts with a 16-byte dispatch header and charges 3 bytes per selected expert (ID and BF16 gate) plus the BF16 hidden vector. Fixed-pitch messages pad the expert-slot section. The two-rank OLMoE fixture used 198,528 actual dispatch user-buffer bytes, comprising 197,985 logical bytes and 543 padding bytes, plus 64 count-exchange bytes per pass. Grouped BF16 returned 197,376 bytes, frozen predictive two-bit returned 37,632 bytes and rotated fitted three-bit stateless returned 43,776 bytes on the same 48 remote pairs. This frozen trajectory isolates format cost. A different trained model trajectory can visit different senders.

## Operational overlap check

[E] The synthetic all-to-all workload ran at hidden widths 1,024 and 7,168, using one or eight records per sending home, balanced and hot placement, four eligible methods, and serial or overlapping schedules. Two warmups precede seven randomized interleaved repeats per cell. The code checks exact returned buffers and combined outputs between the schedules. There are 64 conditions at each of two and four processes, with 896 measured rank-max critical-path samples overall. A private two-matrix, intermediate-width-64 expert surrogate supplies computation. Each trial starts with empty compensation state. The separate rate benchmark primes actual repeated token/sender pairs from adjacent layers. [Two-process samples](overlap_gloo.json) · [Four-process samples](overlap_gloo4.json) · [Revisited-state design](RATE_BENCH.md)

| CPU processes | Hidden width | Hottest rank return bytes (rotated ordinary, 8 records/home) | Serial full p50 / p95 ms | Overlap full p50 / p95 ms |
|---:|---:|---:|---:|---:|
| 2 | 1,024 | 3,200 | 3.03 / 3.80 | 2.81 / 3.30 |
| 4 | 1,024 | 9,600 | 14.08 / 26.20 | 10.56 / 16.48 |
| 2 | 7,168 | 21,632 | 14.07 / 20.16 | 13.59 / 15.43 |
| 4 | 7,168 | 64,896 | 50.63 / 59.05 | 44.26 / 48.95 |

[E] These rows are descriptive observations from the hot placement on one shared-memory host. With two ranks, balanced and hot select the same peer. With four ranks the hottest endpoint receives three ranks’ traffic. The Gloo host interval labeled return timeline closes when the program observes completion, after the home computation. It can include CPU compute and scheduling time even in the serial control. The full critical path and the post-home join have separate readings. The slowest rank can differ between individual stage maxima. Their sum need not equal any one critical path. Physical transport duration, link bytes, achieved NIC/NVLink bandwidth and a distributed serving speedup remain unmeasured.

## CUDA preparation

[F] Offline compilation produced 24 PTX modules (12 specializations each for SM80 and SM90), with encode, decode and combine entry points. The original small fixture exercised 20 path configurations through a host translation of the exact CUDA kernel source, including reset, shuffled arrivals and unused state slots. The additional same-width test compares independent fitted-codec implementations on actual adjacent-layer inputs. Its larger panel exposes rounding thresholds beyond the small fixture. The campaign requires real NVRTC launches, separate rank checks, full-model transport checks and device/topology identity before measurement on a CUDA allocation. [Offline artifacts](offline.json) · [Translated source checks](host_gate.json) · [Captured high-rate checks](RATE_BENCH.md) · [Physical campaign](README.md)

[E] The fast compiled-source host screen rejected the two higher-rate predictive primaries on expanded same-width panels despite their passing four-layer dense CPU rank tests. A separately named ordered encoder corrected all initial sampled packets. Each model’s predictive primary failed again by one byte and one output coordinate on the fixed disjoint-layer check. The ordered repair is frozen at this negative result. [Arithmetic ablation and scope](FIT_BOUNDARY.md)
