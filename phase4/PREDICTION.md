# Shared prediction of OLMoE expert returns

**[E] Decision at the reconstruction gate.** At 784 bytes per remote sender group, the per-expert mean reduced decoded return squared error by 23.4% and the shared rank-32 predictor reduced it by 31.4%. Each improved all 12 development articles. They require 4 and 10 MiB of replicated BF16 parameters per rank, respectively, and no persistent token history when run without feedback. Both advanced to live model development. The numerical evidence here concerns reconstruction on grouped-BF16 trajectories. The live experimental report evaluates language-model quality, routing, and generalization on separately generated trajectories. [Screening rule](prediction_protocol.md) · [Development measurements](prediction_results/feasibility.json)

## Data, target and fitted models

**[F]** Checkpoint revision `9b0c1aa87e34a20052389dce1f0cf01da783f654` of OLMoE-1B-7B-0125 has 16 layers, hidden width 2,048, 64 routed experts per layer and eight selected experts per token. Placement uses eight virtual ranks with contiguous blocks of eight experts. The capture records the native BF16 expert input, gate, selected ID and unweighted expert output for all slots. Per sender, multiply expert outputs by their gates in BF16, sum in FP32 and cast the sender sum to BF16. Sum local and remote groups in FP32 and cast to BF16 for the next layer. The target for coding is one remote sender sum. Token homes follow flattened padded position modulo eight. Actual widths in this capture are 64 fit and 48 development positions, with one window per article. [Capture code](prediction_capture.py) · [Shard hashes, revision, windows and timing](prediction_results/capture.json)

**[F]** The fit set has 48 WikiText articles and 3,072 positions. The development set has 12 different articles and 576 positions. They contain 393,216 and 73,728 routed expert-slot observations across all layers. A tokenizer position appears in eight routed slots within each layer, and positions share document context. The development independence unit for language comparisons is the article. The predictor fitting module reads only the fit and development manifests. It estimates parameters exclusively on fit articles. Streaming five batches required about 2 GiB in the external capture cache. [Fit manifest](results/fit.json) · [Development manifest](results/dev.json) · [Phase-wide split protocol](PROTOCOL.md)

**[D]** For selected experts S on one sending rank, let y be the BF16-rounded sum described above, and let p approximate y. Sender transmits Q(y−pₛ). Home reconstructs pₕ+decode(Q(y−pₛ)). The error is ε_Q+(pₕ−pₛ), where ε_Q is the codec error on the prediction residual. With equal predictions, a lossless residual gives exact recovery in real arithmetic. The causal transformer can amplify, suppress or redirect a change and can choose different experts downstream. The identity supplies no end-to-end loss bound.

**[F]** For the conditional mean, fit one vector bₑ per expert/layer by averaging the raw output with weights proportional to gate². The prediction is Σₑgₑbₑ. Minimizing squared error on individual weighted slots gives this objective. Sender-sum scoring includes cross-expert residual covariance. Scalar and diagonal alternatives fit ridge-regularized elementwise input slopes with intercepts. The unconstrained layer-ridge reference solves the ridge equations in the dual on 512 uniformly spaced fit positions and is naturally limited by the sample rank. The independently fitted expert models explicitly restrict their output to r fitted response directions and solve weighted ridge in that subspace. This factorization imposes a rank bound. [Fit code and coefficients](prediction_fit.py)

**[F]** Shared-rank models fit one PCA input basis V and one output basis U per layer, then fit ridge-regularized expert coefficients Cₑ in latent space and adjust the intercepts. V uses all fit inputs. Output PCA uses one routed slot per fit position, cycled by slot index, after centering by the corresponding expert's fit mean. All learned coefficients, intercepts and bases are stored in BF16; endpoint inference casts them to FP32. The group prediction is Σgₑbₑ + [Σgₑ((hV)Cₑ)]U. The input projection and shared output projection each run once per dispatched sender group. A home implementation can additionally cache hV across different senders for one token. A diagonal-C variant reduces latent coefficient count. [Inference](prediction.py) · [Replicated weights](prediction_results/models)

## What each endpoint knows

| Item [F] | Token home | Expert rank |
|---|---|---|
| Activation | Owns BF16 h after the model's pre-MLP normalization. Mirrors dispatch cast for E5M2. | Decodes BF16 or unscaled E5M2 bytes and converts to BF16. Runs original experts. |
| Routes and gates | Owns the top-8 plan, exact BF16 gates and placement map. | Reads only the IDs and gates belonging to its sender group in router slot order. |
| Prediction | Uses its retained fields and a fitted parameter replica. | Uses byte-decoded fields and an identical parameter replica. |
| Real output and residual | Reads only the return packet and adds its own prediction. | Computes true weighted sender sum, subtracts its prediction, and encodes. |
| State | No token history for stateless prediction. | CR or Echo requires extra sender-local history only in the corresponding experimental arms. |

**[F]** The explicit sender-weighted dispatch record has a 16-byte little-endian header, one uint8 expert ID plus one BF16 gate per local slot, and a BF16 width-d input. Its size is 16+3k+2d bytes. The E5M2 counterfactual costs 16+3k+d bytes. Both endpoints know the format, placement and static predictor version before the job. Under the same sender-weighted ordinary contract every per-token field is already necessary, so the incremental dispatch bytes for either predictor are zero. Under a home-only gating contract, moving gates to the sender costs two bytes per selected expert if it already has the IDs. Such a system also changes where aggregation happens. The historical CPU emulation had no physical network dispatch. [Independent byte decoders](prediction_api.py) · [Bytewise scalar decoder](prediction.py)

**[D]** Initialization or replacement of a complete replicated fit costs up to 4 or 10 MiB of parameter payload per rank under direct installation. On eight ranks, full resident copies total 32 or 80 MiB. Provision once and divide these bytes by the number of served returns when computing amortized deployment costs. A digest, version ID and agreement protocol belong to job setup. This implementation records local weight digests; replication service and network transfer were not measured.

**[E]** In the endpoint proof, the sender reconstructed from independent byte buffers for eight real tokens on layers 3, 8 and 15. Scalar packing and the vectorized implementation matched byte-for-byte. Re-running original BF16 experts matched the capture exactly. E5M2 dispatch changed the maximum absolute raw expert output by 0.3125, 0.65625 and 0.5, respectively. The unchanged home router plan and exact BF16 gates were retained in this isolated intervention. Both endpoints produced identical predictions in all 12 dispatch×layer×predictor combinations. This FP8 experiment isolates dispatch information agreement; the main LM quality results use BF16 dispatch. [Checks and values](prediction_results/endpoint_checks.json)

## Reconstruction screen

**[D]** Let SSEₚ=Σ||y−p||², E=Σ||y||², and T=Σₗ Σⱼ||yₗⱼ−meanⱼ(yₗⱼ)||², with a separate empirical development mean vector at each layer. Sender-sum R²=1−SSEₚ/T, relative residual energy=SSEₚ/E, and absolute RMS=√(SSEₚ/(messages×width)). The actual quantization error ratio divides Σ||p+decode(Q(y−p))−y||² by ordinary Σ||decode(Q(y))−y||². Negative R² is possible for the zero predictor. The relation √(1−R²) concerns centered signal RMS, while actual two-bit error depends on outliers, group scales and level assignment. All methods in this screen use the frozen fitted 2-bit, group-32 physical codec with a 16-byte header, 512 code bytes, 128 FP16 slope bytes and 128 FP16 offset bytes. [Definitions and packet scoring](prediction_fit.py)

| All 16 layers [E] | R² | Residual energy / E | Residual RMS | Decoded RMSE | Decoded SSE / ordinary | MiB/rank |
|---|---:|---:|---:|---:|---:|---:|
| Zero / ordinary | −.025 | 1.000 | .02329 | .005502 | 1.000 | 0 |
| Expert mean | .615 | .376 | .01428 | .004816 | .766 | 4.000 |
| Scalar ridge | .620 | .371 | .01418 | .004807 | .763 | 4.002 |
| Diagonal ridge | .638 | .353 | .01384 | .004724 | .737 | 8.000 |
| Shared rank 8 | .648 | .344 | .01365 | .004667 | .719 | 5.125 |
| Shared rank 32, dense C | .663 | .329 | .01336 | .004556 | .686 | 10.000 |
| Shared rank 32, diagonal C | .625 | .366 | .01410 | .004774 | .753 | 8.063 |

**[E]** On 44,445 remote groups, mean and shared32 returned per-article SSE ratios ranging from .713 to .889 and .624 to .826, respectively. Effects vary substantially across depth. Layer 2 supplied 48.4% of the clean target energy but only 0.8% of ordinary codec error. Layer 15 supplied 54.0% of ordinary codec error and layer 14 another 19.5%. Shared32 had layer-wise R² from .056 to .999 and codec SSE ratios from .075 to .918. Within-expert centered R² uses a separate weighted-output mean for each expert/layer. At layer 8, 48 of 64 experts had negative centered R², over 8–199 development routes per expert, even though the pooled sender-sum R² was .589. The denominator and unit of analysis matter here. [Layer values](prediction_results/layer_diagnostics.csv) · [Expert values](prediction_results/expert_diagnostics.csv)

**[E]** Layer 8 illustrates shape change. At ordinary, mean and shared32 respectively, the 99.9th percentiles of sampled absolute components were .02319, .02125 and .02113. Median 32-channel ranges were .01257, .01220 and .01212. The 99th percentile of each row's peak/RMS was 15.53, 21.63 and 10.14. Reducing total energy can leave or increase standardized outliers. All layers include absolute quantiles, group range quantiles and distributions of row peaks relative to row RMS. [Layer 8 measurements](prediction_results/layer08.json)

**[E]** Reading the actual FP16 fields of all 44,445 development packets per method yielded 2,844,480 slope/intercept pairs each. Ordinary, mean and shared32 had median transmitted slopes of .003582, .003551 and .003489. Their 99th-percentile slopes were .08038, .06964 and .06506, and their maxima were 15.914, 3.039 and 2.660. The largest step sizes contracted much more than the median. Median signed intercepts were −.005276, −.005219 and −.005135. All slopes and intercepts were finite and nonzero. Per-layer and pooled results include minima, maxima, nine interior quantiles, frequency of each sign, signed-zero counts and the number of distinct binary16 patterns. [Physical parameter distributions](prediction_results/wire_scales.json) · [Wire parser and independent decoder check](prediction_scales.py)

**[E] Three-layer diagnostics.** Layers 3, 8 and 15 were chosen before evaluation of costly independent factors. The table covers the same 8,242 remote groups for every entry. The parameter sizes extrapolate the specified architecture to all 16 layers. Model fitting and selection did not use these reduced-budget post-screening controls to change the promoted families. [Rank probes](prediction_results/feasibility.json) · [Additional factor-sharing and label controls](prediction_results/budget_controls.json)

| Predictor | R² | Decoded SSE / ordinary | BF16 MiB/rank for 16 layers |
|---|---:|---:|---:|
| One shared mean per layer | .015 | .899 | .063 |
| Expert means cyclically misassigned within sender | −.218 | 1.134 | 4 |
| Correct expert means | .271 | .676 | 4 |
| Layer ridge, shared 512-sample dual | .234 | .703 | 68 in diagnostic representation |
| Independent rank 1 | .366 | .582 | 12 |
| Shared input only / expert output, rank 2 | .305 | .640 | 12.125 |
| Expert input / shared output only, rank 2 | .339 | .617 | 12.125 |
| Separate placement-cluster bases, rank 8 | .349 | .594 | 12.125 |
| Shared rank 8 | .332 | .610 | 5.125 |
| Shared rank 32 | .374 | .564 | 10 |
| Independent rank 8 | .453 | .486 | 68 |
| Independent rank 16 | .475 | .465 | 132 |
| Independent rank 32 | .491 | .449 | 260 |
| Independent rank 128 | .509 | .433 | 1,028 |

**[E/D]** Under the same 12.125-MiB budget and 135,000 projection/coefficient MACs per slot per endpoint, shared32 has the lowest three-layer pooled SSE among these measured candidates. Independent rank 1 uses about 4,096 projection MACs per slot and performed better at layers 3 and 8; layer 15 shifts the total to shared32. Under a tighter 40,000-MAC ceiling, independent rank 1 has the lowest pooled ratio among the listed affordable candidates. These ceilings exclude the common gate-weighted bias addition. Shared dense-C has worst-case 2dr+r² MACs for one group with one slot before gating. Independent rank r uses 2dr per slot. Comparing rank 32 at the same approximately 132k projection budget illustrates the cost of replication: independent32 achieved lower three-layer SSE while requiring 260 MiB. Projected structures and ceilings describe resource budgets; they do not establish superiority on new language-model data. [Common-budget results](prediction_results/budget_controls.json)

## Live development forwards

**[E]** On the same 12 development articles, with actual perturbed hidden states routed in every subsequent layer, the fitted 784-byte ordinary codec had mean article NLL 3.49957. Both stateless predictors improved this to about 3.41. Shared32 had lower trace reconstruction SSE than mean, yet mean had slightly lower stateless NLL on these articles. Adding CR to the mean worsened its development NLL; adding CR to shared32 improved it. Native BF16 NLL was 3.31515. These are development point estimates and the interval analysis for the frozen configurations belongs to the separate confirmation panel. [Matched development batches](results/dev) · [Live predictive batches](results/dev_extra) · [Full forward code](live4.py)

| Mean article NLL [E] | No prediction | Expert mean | Shared rank 32 |
|---|---:|---:|---:|
| No compensation | 3.49957 | 3.40576 | 3.41106 |
| Frozen CR, gain .75 | 3.41659 | 3.44441 | 3.35888 |
| Single EMA adaptation, β=.3 | 3.42230 | 3.37787 | 3.37114 |
| Single EMA adaptation, β=.7 | 3.45180 | 3.40309 | 3.37202 |
| Compact dual EMA adaptation | 3.41442 | 3.38500 | 3.37480 |

## CPU cost, deployment envelope and numerical proof

**[D]** With m remote sender groups, s remote expert slots, width d and rank r, one shared32 endpoint uses 2mdr + sr² + sr + sd MAC-equivalents including latent gating and bias aggregation. Mean uses sd. Per-layer weights for shared32 are 2dr + 64(r²+d), and the per-expert rank-32 alternative requires 64(2dr+d). Independent rank-32 adds 131,072 projection MACs per expert per endpoint against 6,291,456 projection MACs for the original SwiGLU expert, or 4.17% across both endpoints before bias, gate, transfer and kernel overhead. For shared-basis dispatch with k>1, hV and the output projection are shared across the k slots. The current live home recomputes hV for each sender group; caching could avoid 196,608 and 32,047,104 home MACs for the two illustrative batch sizes below.

| One-thread M4 CPU [E] | Remote groups / slots | Return / dispatch bytes | Proxy MACs per endpoint | Distinct / no-reuse BF16 parameter bytes per endpoint | Encoder / receiver ms |
|---|---:|---:|---:|---:|---:|
| One token, ordinary | 4 / 6 | 3,136 / 16,466 | 0 | 0 | .118 / .038 |
| One token, mean | 4 / 6 | same | 12,288 | 24,576 / 24,576 | .280 / .179 |
| One token, shared32 | 4 / 6 | same | 542,912 | 299,008 / 1,085,440 | .424 / .350 |
| 128 tokens, ordinary | 617 / 898 | 483,728 / 2,539,798 | 0 | 0 | 8.28 / 1.96 |
| 128 tokens, mean | 617 / 898 | same | 1,839,104 | 258,048 / 3,678,208 | 13.03 / 6.54 |
| 128 tokens, shared32 | 617 / 898 | same | 83,658,816 | 649,216 / 167,260,160 | 18.54 / 11.59 |

**[F/E]** Encoder time includes sender prediction, subtraction and packing. Receiver time includes local prediction, unpacking and addition. Timings exclude common dispatch creation, expert forwarding and network time. A one-token input can produce several remote messages. Eleven order-rotated samples after warm-up are summarized by medians. The table uses the ordinary timing measured within the shared32 block. At 128 tokens the predictive encoders each peaked at 17.18 MiB of incremental PyTorch allocations plus a separately measured 0.60 MiB Python/NumPy peak. The mean and shared32 one-token PyTorch encoder peaks were .163 and .329 MiB. Persistent token state is zero with feedback off. Logical parameter reads assume respectively fully reused active weights and rereading all weights per use. GPU DRAM traffic, cache hit rate and bandwidth remain unmeasured. Fitting times conditional on cached inputs were 1.30 s for means and 2.63 s for shared32 across 16 layers. Capturing fit and development took about 142 s and 35 s. Validation I/O and scoring add to reproduction time. [Timings, allocator peaks, raw samples and byte counts](prediction_results/cpu_cost.json) · [Deployment scenarios](COST.md)

**[D]** A deployment that attempts to materialize no-reuse shared32 weights at 128 tokens would demand about 167 MB per endpoint for this layer alone. At an assumed effective 1 TB/s that takes at least 167 µs on that endpoint before arithmetic and other traffic. A fully reused cold-weight working set of 649,216 bytes would require about .65 µs under the same illustrative bandwidth. Neither scenario is a hardware measurement. Reducing 4,112 BF16 return bytes to 784 saves 3,328 bytes per sender group at fixed routing. Prediction and matched ordinary each already return 784 bytes. Their individual packets have equal serialization cost; fan-out and the achievable quality–rate frontier can differ. A real network speed claim requires an actual multi-rank benchmark and a critical-path profile.

**[E]** Across the 12 local precision cases, sending the true FP32 residual in little-endian bytes and adding the receiver's prediction restored each group within 2.99×10⁻⁸ absolute error. Direct FP32 addition before one BF16 reduction made 4/12 combined tensors bit-exact, with maximum combined component difference .0004883 across all cases. Restoring the expected group BF16 format before summation made all 12 combined tensors exact. An FP64 arithmetic control reproduced every combined reference exactly. In a separate actual 16-layer model pass, both predictive methods with FP32 residuals and canonical BF16 group restoration matched all 402,432 grouped-reference logits and every router ID on eight development tokens. Two and three individual group components respectively differed after BF16 restoration for mean and shared32; no downstream logit differed on this prompt. This control tests the expected grouped reference. The frozen model's original expert summation order is a separate baseline. [Physical controls](prediction_results/endpoint_checks.json) · [All-layer parity](prediction_results/full_precision_model_parity.json)

**[E]** Rounding only the home prediction to BF16 multiplied decoded return SSE by .99998–1.00385 across those 12 cases. Deliberately scaling the home prediction by 1.02 raised the ratio to as much as 1.745. A single token's standalone call could differ from its larger-batch result by up to 2.38×10⁻⁷ due to FP32 matrix reduction ordering. Endpoint batching is aligned in the measured BF16 deployment. A heterogeneous-device implementation must test its own rounding and tie behavior. Source access is restricted by constructing the sender from serialized dispatch and the home from its retained plan. [Controlled mismatches](prediction_validate.py)

## Reproduction

**[E]** With the original two-thread fitting setup, a separate all-layer refit reproduced every BF16 tensor of both promoted predictors bit-for-bit. Each layer/expert had 26–2,563 routed fit observations. Replacing every other token’s activations and gates by NaNs and its route IDs by invalid sentinels left both independent endpoint outputs unchanged for the target token in every layer. The replay records hashes for the promoted weights, code and fit manifest. Reproducibility across different linear algebra libraries, processor types or precision modes remains an external validation question. [Full refit and token-isolation audit](prediction_results/replay.json)

**[F]** The following commands run from the repository root after the phase-wide document preparation. The supplied weights and tables can be inspected directly. Use a fresh sibling directory if recomputing these artifacts because the fit runner resumes completed layers. The cache location stores the roughly 2 GiB raw captures outside the repository. Python, PyTorch, Transformers and model snapshot match the project's recorded local environment.

```sh
mkdir phase4-prediction-repeat
cp phase4/prediction*.py phase4-prediction-repeat/
mkdir phase4-prediction-repeat/results
cp phase4/results/{fit,dev}.json phase4-prediction-repeat/results/
export RECT_PRED_TRACE="$HOME/Library/Caches/rectification-phase4/pairs-repeat"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
PY="$HOME/Library/Caches/errorledger-env/bin/python"
RUN=phase4-prediction-repeat
"$PY" -B "$RUN/prediction_capture.py" --batch 12
"$PY" -B "$RUN/prediction_fit.py" --threads 2
"$PY" -B "$RUN/prediction_report.py"
"$PY" -B "$RUN/prediction_validate.py"
"$PY" -B "$RUN/prediction_parity.py"
"$PY" -B "$RUN/prediction_cost.py"
"$PY" -B "$RUN/prediction_budget.py"
"$PY" -B "$RUN/prediction_replay.py"
"$PY" -B "$RUN/prediction_scales.py"
```
