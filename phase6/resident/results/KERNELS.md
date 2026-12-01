# GPU work and persistent resources

[E] The two endpoints operate on distinct input and parameter buffers. The ordinary and predictive paths consume identical captured message sets. All kernel medians below use completed M4 GPU command-buffer intervals, in microseconds, on the PyTorch MPS stream. Five warmups precede 25 randomly interleaved measurements per arm. The last column is the ratio of median device times, with a paired repeat-bootstrap interval. GPU clocks and concurrent CPU quality jobs can change absolute values. The ratio uses its own interleaved ordinary comparator.

| Model | Active returns | Grouped BF16 | Rotated ordinary | Direct frozen predictor | Rank-summed owner | Batched GEMM + rank | GEMM/ordinary [95%] |
|---|---|---|---|---|---|---|---|
| granite | 8 | 18.4 | 25.1 | 331.3 | 348.0 | 235.5 | 9.37 [9.21, 9.47] |
| granite | 96 | 35.6 | 75.4 | 610.6 | 574.9 | 487.3 | 6.47 [6.43, 6.53] |
| granite | 1024 | 245.9 | 634.6 | 4,078.1 | 3,570.8 | 2,178.3 | 3.43 [3.43, 3.45] |
| granite | 4096 | 373.0 | 790.4 | 5,920.1 | 4,934.5 | 3,304.7 | 4.18 [3.41, 4.52] |
| olmoe | 8 | 18.5 | 28.4 | 465.6 | 469.7 | 274.6 | 9.68 [9.50, 9.85] |
| olmoe | 96 | 59.0 | 175.0 | 1,242.7 | 1,003.3 | 928.3 | 5.31 [4.49, 7.07] |
| olmoe | 1024 | 264.2 | 681.2 | 4,892.1 | 3,806.6 | 2,293.5 | 3.37 [3.32, 4.18] |
| olmoe | 4096 | 730.4 | 1,235.2 | 8,409.6 | 7,164.4 | 5,140.3 | 4.16 [3.94, 4.38] |

[E] The same-burst ratio for the fastest predictive variant remained above 2× at both large sizes on both architectures. Rank-space expansion helped, and the batched FP32 projection reduced computation time further. The results fail the requested 1.5× feasibility threshold on this device. A dedicated native command-queue control independently times frozen versus rank-summed arithmetic without the Torch dispatch interface. [All comparisons, p95 and host times](kernel_summary.csv) · [Stage observations](stage_summary.csv)

## Latency attribution

[F] The stage CSV measures input casts, sender and owner projections, per-message latent mixing, sender expansion and bias, fused packing/q8 maintenance, owner latent reduction and receiver reconstruction. Stage timings isolate kernels and include launch costs, so they do not add up to a fused-path time. The sealed Phase 5 diagnostics separately materialize subtraction, history application, scale fitting and code reassignment, packing, local reconstruction, q8 storage and prediction addition. These arithmetic routines are unchanged in the direct encoder. [Original isolated codec stages](../../../phase5/results/stages)

| Model | Controlled operation | Host p50 µs | Device p50 µs |
|---|---|---|---|
| granite | sync_only | 0.5 | — |
| granite | allocator_recycled | 12.3 | — |
| granite | host_to_reused_mps | 355.9 | 76.2 |
| granite | gpu_to_reused_mps | 245.0 | 11.5 |
| granite | parameter_scan | 270.5 | 21.0 |
| granite | q8_reset | 264.7 | 14.7 |
| olmoe | sync_only | 0.5 | — |
| olmoe | allocator_recycled | 13.8 | — |
| olmoe | host_to_reused_mps | 340.9 | 103.5 |
| olmoe | gpu_to_reused_mps | 255.3 | 18.6 |
| olmoe | parameter_scan | 295.6 | 42.7 |
| olmoe | q8_reset | 264.7 | 21.2 |

[F] The installation probe copies one entire layer of BF16 parameters into an existing MPS buffer. The GPU-to-GPU copy uses equal bytes and preallocated endpoints. The scan reads each parameter once and writes one partial sum per 32 coordinates. Logical reads may hit cache. The allocation control exercises the warmed PyTorch pool without GPU work. The empty synchronization control includes timer-call overhead. Changing q8 scales and bank values to zero in the same storage demonstrates forward reset and reuse. Other raw observations time construction of each workspace. The GPU timer retains the actual native command buffers at the boundaries of each MPS-stream region and uses GPUStartTime and GPUEndTime after synchronization. A region with several command buffers can include device scheduling gaps. [Attribution and alias probe](attribution.json) · [Timer](../timer.mm)

[D] Per width d, rank r, m remote groups, t tokens, and k selected remote expert slots, the original two-endpoint schedule uses (m+t)dr input MACs, 2kr² mixing MACs, 2mdr expansion MACs and the gated expert intercept terms. One expansion per home token changes 2mdr to (m+t)dr when all participating tokens have remote returns. The reduction costs up to mr additions, and each active bias must still be applied. The benchmark charges its t allocated rows, including any local-only rows. In the GEMM path, physical BF16 U and V are also cached as FP32 and MPS inputs are converted using shared reusable FP32 workspace. The prototype allocates common diagnostic buffers, including a full owner output scratch even in rank-only mode. The allocation observations report the implemented capacity.

[H] Batched accelerators and production group/pack fusion could change these costs on NVIDIA. The measured sender quantization/q8 update, casts, bias addition and receiver combination remain on the dependency path. Eliminating a host transfer alone is insufficient to establish a deployment advantage.
