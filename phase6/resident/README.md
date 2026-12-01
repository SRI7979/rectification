# Resident expert returns on one Apple M4

[F] The live adapter runs the original Granite attention, BF16 expert products, native gating precision and KV cache on MPS. A custom Metal shader reads the MPS tensors on the Torch stream, groups the gate-weighted outputs on the GPU, updates q8 histories, writes actual packets and returns an MPS tensor directly to the next model layer. The direct path eliminates the Phase 5 adapter’s repeated predictor installations, CPU staging of gate-weighted vectors, blocking per-layer standalone Metal calls, and CPU restoration of combined outputs. The publisher’s segmented expert GEMMs still require each layer’s 32 expert counts on the host. Its experts execute on the GPU. The measured latency includes that inherited synchronization. [Original adapter](../../phase5/metal/resident_granite.py) · [New adapter](live.py) · [GPU group/receive kernels](device.metal)

[F] Two physically distinct predictor replicas and independently reconstructed sender and owner operands preserve the decentralized information contract in this single-device experiment. The sender receives BF16 dispatch vectors and only its participating expert IDs and gate weights. The receiver consumes the packed return, home route plan, local contributions, dispatched inputs and its own parameters. The single GPU avoids network transport. Tensor aliasing is demonstrated by a custom shader reading and updating a sliced MPS tensor after a Torch operation and a following Torch operation reading the same storage, with sentinels outside the slice unchanged. This verifies direct buffer interoperability on the tested stack. Dispatch packing, device-resident copies of sender metadata/inputs, GPU kernels, and the publisher count transfer still carry costs. [Alias and installation tests](results/attribution.json)

[F] Eight virtual sender ranks use contiguous expert placement. The compact benchmark schedules the exact active message list from sealed developer traces. In full inference a predictable capacity of seven remote slots per token avoids returning an active count to the CPU. Device code identifies active rows and records only real remote returns in traffic accounting. Inactive rows occupy workspace and some fixed-grid threads; no inactive rows are charged as transmitted bytes. A physical transport would still need device-side compaction or variable splits. The receiver reads each tagged packet's full/half/bypass decision, applies the expert-specific bias weights and combines local BF16 groups in rank order. [Packet tests against the strict Phase 5 Metal reference](results/packet_checks.json) · [All-local, reset and token isolation](results/isolation.json)

[D] In the frozen formulation each endpoint computes a shared projection of its dispatched hidden input and a gate-weighted 32-dimensional latent *per sender group*. Both use expert-specific 32×32 coefficients and full-width expert intercepts. The sender had already expanded once per participating group in Phase 5. The owner had already reused one token input projection across senders. Phase 5 also fused the final per-group expansion with packing/combine. Phase 6's new owner sums the received, header-scaled latent vectors first and expands once per token. It separately accumulates header-scaled expert biases, decoded residuals and local contributions. Finite-precision ordering changes despite the real-arithmetic identity. A second implementation performs batched FP32 input and sender output GEMMs using explicit conversions of the frozen BF16 weights. The home and sender never share a computed latent. Reassociation keeps the frozen sender packet unchanged. Batched GEMM changes sender reduction order and is a separate approximate implementation.

[E] Direct frozen arithmetic matched the Phase 5 device oracle’s packets and BF16 outputs for all 1,376 sampled real returns in the 24 architecture/codec/layer cases. Across those cases the rank-only accept/half/bypass and reordering tests preserved packets and q8 history, with observed output relative RMS at most 4.67×10⁻⁵ versus the original accumulation order. This comparison concerns the grouped return at each tested layer. Full model trajectories have their own measurements. [Quality screen](PROTOCOL.md) · [Device measurements and attribution](results/KERNELS.md) · [Complete real Granite inference](results/SERVING.md) · [Prompt quality versus request latency](results/quality_latency.png)

## Reproduce

[F] Use the previously pinned local Torch 2.7.1 / Transformers 4.48.1 environment, the Phase 4 model caches, the Phase 5 fit/development captures, macOS with the same Metal feature set and the Apple command-line compiler. The microbenchmarks run in one process and fit on the M4. The native helper uses the public Torch MPS C++ command-buffer interface only for device timings. An attempted pair of Torch 2.7.1 MPS timing events blocked at event elapsed-time retrieval on this host. The reported timings use the native command-buffer GPU timestamps. Run the full pretrained Granite timing without other model jobs. Regenerate in a separate copy to preserve archived results.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
export GRANITE_THREADS=1 OMP_NUM_THREADS=1
python -B phase6/resident/packet_check.py
python -B phase6/resident/isolation.py
python -B phase6/resident/attribution.py
python -B phase6/resident/micro.py
python -B phase6/resident/live.py probe
python -B phase6/resident/live.py run
python -B phase6/resident/summarize.py all
python -B phase6/resident/figure.py
python -B phase6/resident/verify_resident.py
```

[F] The shared low-rank estimator uses frozen historical weights and the BF16 packet protocol. Primary near-BF16 3-bit/4-bit tests use their own quality study. Timing here measures a local implementation only. [Phase 5 fusion](../../phase5/metal/fused.md) · [Original predictor cost study](../../phase5/results/PREDICTOR_COST.md)
