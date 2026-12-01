# Every Bit Counts · Granite-1B transfer

[E] The frozen OLMoE primary scored 2.9446 nat per Granite token on 32 fresh WikiText articles (2,559 targets). Its NLL difference from native BF16 was +0.1618 with a paired 95% interval [+0.1217, +0.2007]. The one-sided 95% upper excess NLL (+0.1947) exceeded the prespecified log(1.02) = 0.0198 margin.

[F] This is a secondary transfer on passages shared with the OLMoE confirmation. The 32 independently sampled articles drive the uncertainty interval. The same articles and text go to every Granite arm. Fit articles are disjoint. Separate tokenizer vocabularies preclude an absolute cross-model NLL comparison.

## Quality and resources

[E] Each distinct arm appears once. Role aliases identify coincident choices. Return totals reflect each arm’s own live routing. The return budget includes headers and scale metadata. State is the maximum observed tensor allocation per padded position. Grouped BF16 uses the same wired grouping as compression.

| Frozen roles | NLL | PPL | Next-token accuracy | Logit RMSE | Top-8 set changed | Return B/packet | Total return MiB | State KiB/position | Proxy MiB/rank |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 2.7827 | 16.16 | 47.56% | 0.0000 | 0.00% | — | — | 0.00 | 0.00 |
| grouped | 2.7829 | 16.17 | 47.56% | 0.1014 | 4.27% | 2064 | 608.96 | 0.00 | 0.00 |
| primary, single, predict_finalist | 2.9446 | 19.00 | 43.53% | 0.9517 | 50.24% | 400 | 118.04 | 7.22 | 6.00 |
| ordinary, stateless_rotation | 3.0134 | 20.36 | 42.71% | 1.0822 | 49.35% | 400 | 118.11 | 0.00 | 0.00 |
| matched, fitted_ordinary, fitted | 3.0938 | 22.06 | 42.83% | 1.3078 | 52.77% | 400 | 118.19 | 0.00 | 0.00 |
| dual | 3.9063 | 49.71 | 32.04% | 1.9517 | 70.80% | 400 | 118.32 | 14.44 | 1.50 |
| frozen_cr | 3.0794 | 21.74 | 42.05% | 1.2300 | 57.60% | 400 | 118.07 | 7.22 | 0.00 |
| dual_unpredicted | 2.9686 | 19.47 | 43.38% | 0.9865 | 49.20% | 400 | 118.05 | 14.44 | 0.00 |
| predict_stateless | 2.9671 | 19.43 | 43.18% | 1.0238 | 48.08% | 400 | 118.12 | 0.00 | 6.00 |
| predict_cr | 2.9611 | 19.32 | 44.28% | 1.0094 | 52.81% | 400 | 118.07 | 7.22 | 6.00 |
| predict_dual | 2.9396 | 18.91 | 43.61% | 0.9505 | 48.77% | 400 | 118.00 | 14.44 | 6.00 |
| fitted_echo | 3.0432 | 20.97 | 43.02% | 1.2251 | 53.20% | 400 | 118.08 | 14.44 | 0.00 |


[E] The primary serialized 123,778,800 return bytes across 309,447 remote sender packets. Its route-conditioned return saving was 80.6% against 2,064-byte grouped BF16 packets. Including BF16 dispatch and its route header, IDs and gates gives 40.3% modeled round-trip byte reduction. Network transport was emulated.

## Primary contrasts

[E] Paired article bootstrap, 16,000 resamples. Negative loss differences favor the frozen primary. These exploratory 95% intervals have no family-wise adjustment.

| Comparator | Primary minus comparator, nat/token | Paired 95% interval |
|---|---:|---:|
| ordinary | -0.0689 | [-0.0988, -0.0386] |
| single | +0.0000 | [+0.0000, +0.0000] |
| dual | -0.9617 | [-1.1273, -0.7978] |
| dual_unpredicted | -0.0241 | [-0.0622, +0.0158] |
| fitted | -0.1492 | [-0.1927, -0.1087] |
| stateless_rotation | -0.0689 | [-0.0988, -0.0386] |
| grouped | +0.1617 | [+0.1222, +0.2006] |
| native | +0.1618 | [+0.1217, +0.2007] |

## What the predictor reconstructed

[E] With separately fitted parameters, 2-bit coded SSE on the same 12 development articles fell by 63.4% for the mean and 76.1% for shared32. Every article improved for both proxies. Both endpoints reproduced each prediction bit for bit. Centered R² was 0.833 and 0.989, respectively, using a per-layer held-out mean and summing variance across layers. Layers 5 and 23 (zero-based) contributed 99.6% of the total target energy. Median per-layer R² was 0.058 and 0.109. Median per-layer coded SSE ratios were 0.921 and 0.871. [All layer and article observations](granite_results/probe.json)
![Target energy share and per-layer coded errors on Granite](granite_results/probe_layers.png)

## Architecture and parity

[F] Pinned IBM revision `d91cbed802d85eb1b32374623331f6ab2b37403a` uses 24 layers, width 1,024, SwiGLU width 512, 32 routed experts and top-8 gating. Each rank holds four contiguous expert IDs. There is no shared expert. Input embeddings are multiplied by 12, both layer branches by 0.22, attention scores by 1/64 and the final logits by 1/6. The 16 query heads share 8 key/value heads. RMSNorm epsilon is 10⁻⁶. Each router casts the logits to FP32, softmaxes only the selected top eight logits, then casts gates to BF16. [Pinned IBM configuration](https://huggingface.co/ibm-granite/granite-3.0-1b-a400m-base/blob/d91cbed802d85eb1b32374623331f6ab2b37403a/config.json)

[E] Publisher shards contained 5,539,854,072 bytes in FP32 safetensors. Both original SHA-256 checks passed during deterministic nearest-even conversion into 2,769,940,344 bytes of BF16 safetensors used identically in every arm. Embedding and LM head are separately serialized but identical after casting. The model ties them, leaving 1,334,625,280 distinct parameters. The conventional Hugging Face from_pretrained loader, memory-mapped native model and codec-disabled paths agreed bit for bit on both test prompts for LM logits and every layer’s router logits, gates and selected IDs. [Checkpoint manifest](granite_results/checkpoint.json) · [Parity evidence](granite_results/parity.json) · [Independent loader evidence](granite_results/canonical.json)

[F] Gate-weighted contributions are summed in FP32 within each sender, rounded once to BF16, and recombined in FP32 and rounded to BF16. The native module instead adds sorted BF16 expert returns directly. The report independently recounts changed sets, remote sender packets and dispatch slots from saved uint8 route IDs for each forward. Native gates are preserved as raw BF16 words. The grouped BF16 row measures that arithmetic change. Every independent forward creates a new ledger. The next native layer always reads the preceding simulated reconstruction.

[F] BF16 predictor parameters, when used, were estimated for this checkpoint alone from 48 separate fit articles with the OLMoE-estimated architecture and hyperparameters fixed. The scalar codebooks are the frozen Phase 3 fitted codebooks. Rotation and feedback settings transfer as selected on OLMoE. Branch MAC, temporary storage, cache/read traffic, actual encoded packet bytes and timings are distinct costs. Single-host encoder/decoder timings include Python operations and cannot establish a distributed speedup.
[D] For one remote packet of width d with k routed experts, the expert-mean proxy costs approximately kd multiply-accumulates per endpoint. The shared rank-r implementation computes its input/output projections once per remote packet at each endpoint, for approximately 2dr + k(r²+r+d) multiply-accumulates including gated means and latent accumulation. Exact packet/slot counts determine the reported totals. The accompanying BF16 parameter byte counts describe fetching each required factor or expert row per packet without inter-packet reuse. Caches, casting, launch overhead and actual device bandwidth require measurement.

[E] [Per-role costs, point estimates, intervals and paired contrasts](granite_results/summary.json) · [Frozen transfer roles, document IDs and token sequences](granite_results/transfer_plan.json) · [Calibration evidence](granite_results/fit.json)
