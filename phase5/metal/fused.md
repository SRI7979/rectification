# Fusing the final shared32 projection

[E] At 4,096 remote returns, fusing the final shared32 projection into the encoder and receiver lowered median M4 GPU latency by 4.6–5.5% across both widths and both frozen algorithms. A second burst with reversed allocation and sweep order measured reductions of 2.3–3.7%. At eight messages fusion was slower in every case in both bursts. Use the fused path as a large-message engineering option pending target-hardware measurements. The eight-message results favor keeping the separate projection.

| At 4,096 messages | Scalar p50 / p95 ms | Fused p50 / p95 ms | Removed full-width workspace | Median change, repeat |
|---|---:|---:|---:|---:|
| Granite, stateless | 4.399 / 5.053 | 4.195 / 4.762 | 32 MiB | −2.9% |
| Granite, single EMA | 4.110 / 4.290 | 3.892 / 4.070 | 32 MiB | −3.7% |
| OLMoE, stateless | 7.664 / 8.533 | 7.240 / 8.240 | 64 MiB | −2.3% |
| OLMoE, single EMA | 8.038 / 8.398 | 7.634 / 7.988 | 64 MiB | −3.1% |

[E] At 96 Granite returns, the single-EMA sender projection plus fitted pack fell from 169.6 to 156.1 µs. The receiver projection plus combine rose from 124.8 to 161.8 µs. Median full-path time increased from 617.1 to 639.4 µs. At the same count and OLMoE width, full-path time fell from 1,094.9 to 1,075.5 µs. Both directions repeated in the second burst. Granite single EMA at 1,024 had a large difference of marginal medians and a within-burst paired interval spanning zero. Use the separate raw distributions when investigating this point. [All sizes and components](../results/fused/summary.csv) · [Second burst](../results/fused/replication.csv) · [Figure](../results/fused/fusion.png)

[F] The fused path keeps each endpoint's original token projection and gated latent mix. The encoder computes the final FP32 projection and gated bias in registers, subtracts it from the BF16 sender contribution, and feeds the result directly to the frozen fitted parameter calculation. The same kernel packs the physical 2-bit record and optionally updates the Q8 ledger. The receiver expands its independently computed latent in the unpack/FP32 accumulation kernel. It inserts the home contribution in sender order and rounds the final output to BF16. Separate packet-arrival and local prediction indices preserve identity when returns are reordered. The implementation uses always-on prediction and the frozen scalar arithmetic order. Adaptive prediction flags and the tiled-matrix implementation require separate integration. [Metal source](fused.metal) · [Harness](fused.py)

[D] For M messages and H channels, the two materialized FP32 prediction arrays occupy 8MH bytes. Writing and then consuming both arrays accounts for 16MH logical bytes. The complete path uses six launches, down from eight. The production fused constructor allocates neither full-width array. Its measured live buffer reduction is 8MH plus 4H+16 bytes from unused sign/codebook buffers. Both timing paths substitute a four-byte placeholder for unused diagnostic outputs. Persistent prediction weights, state storage, return stride and physical application payload stay equal. Hardware memory traffic depends on caching and was not measured by counters.

[E] Diagnostic variants exported sender and home predictions, sender-local reconstruction and receiver FP32 restoration on 688 returns from three recorded development layers per model and both arms. These values matched their scalar equivalents bit-for-bit, alongside packets, compact state, outputs and shuffled receive-order results. The maximum relative RMS prediction difference against the independent CPU predictor was 6.60×10⁻⁷. A second comparison used all 16 OLMoE and 24 Granite layer captures, twelve positions per model, and independent recurrent histories across layers. It verified 4,694 returns, 4,358 revisits and 2,572,640 serialized bytes across both arms. Every packet, BF16 combine result and full Q8 bank matched. This is development trace parity. Full-model quality estimates remain those of the separately scored scalar implementation. [Diagnostic gate](../results/fused/parity.json) · [Granite trajectory](../results/fused/trajectory-granite.json) · [OLMoE trajectory](../results/fused/trajectory-olmoe.json)

[F] Timing covers both independent endpoint predictors, actual fitted packing, compact history where applicable, unpacking and combination in one GPU command buffer. Frozen and fused implementations used the same captured weights, routes, message ordering and BF16 data, with independent state. Each of six warmup pairs and 31 measured pairs randomly alternated which implementation ran first. Sender/receiver stage intervals used 13 measured pairs each. The independent check repeated 8, 96 and 4,096 using eight warmups and 19 measured pairs, reverse size/model/arm order, reverse allocation order and a different paired-order seed. Large batches reuse real captured inputs under distinct token IDs. Concurrent model work shared the M4 and unified memory. The files include research-process presence, host load, synchronized host intervals, GPU command-buffer samples and paired bootstrap intervals conditional on each burst. This experiment measures resident kernels. It excludes model execution, host transfers, buffer construction and physical network communication.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python phase5/metal/fused.py check
python phase5/metal/fused.py bench
python phase5/metal/fused_recheck.py
python phase5/metal/fused_summary.py
```
