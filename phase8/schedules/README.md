# Development layer schedules and entropy coding

[F] The prospective policy and candidate identifiers are fixed in [PROTOCOL.md](PROTOCOL.md). Data here are from 48 historical fitting articles and 12 separate historical development articles. The diagnostics use two fitting positions per title and eight development positions per title in every layer, with eight virtual owners. The full-model development comparison uses all scoreable positions in the same 12 development titles. Neither selection nor calibration reads a fresh article outcome.

## Technical audit

1. Check a selected source position in `results/{model}/layerLL.json`. The archive hash, original flattened batch coordinate and document index identify it. In [diagnose.py](diagnose.py), an expert ID maps to `id // (num_experts // 8)` and a token's home is its original row modulo eight. For fitting archives assembled across batches, each source document retains its original batch-local position as well. The code groups the BF16 gate-times-expert products in FP32 and rounds each group to BF16.
2. At fixed native hidden states and routes, the diagnostic quantizes each remote dispatch, evaluates the selected frozen expert with that decoded input and restores each grouped return. For a dispatch/return action, its layer score is the sum over sampled tokens of the squared norm of the summed remote sender errors, divided by the corresponding energy of the original sum of remote contributions. Local senders receive their original input and contribute no communication error in this diagnostic. Replaying unquantized dispatch against the saved BF16 grouped targets reproduced every coordinate on all 40 model layers in this sample. See [diagnose.py](diagnose.py) and [per-layer measurements](results).
3. Check the choice of common low-bit dispatch, development primary, per-layer eligible predictors, and greedy byte-constrained schedule in [policies.py](policies.py). The proxy weights every layer equally after normalization. It excludes downstream error amplification, changed routing and cancellation across different layers. The archived selected schedule uses FP8 and fitted four-bit returns on both models. The rotated three-bit option was offered to the optimizer for every layer and selected on zero layers under these budgets. The subsequent full-model scorer runs each schedule independently and recomputes downstream routing. [Full-model path](../codec/live.py)
4. Read the fit-only fixed-step and frequency tables in [OLMoE tables](results/olmoe_tables.json) and [Granite tables](results/granite_tables.json). The table installation per layer per independent forward is 56 directed links times 32 bytes of frequency counts plus four bytes for a fixed step, if applicable. Each length precedes the rANS stream, which begins with a four-byte final state. The receiver can scan concatenated messages using those lengths and four-byte alignment. The one table per condition is shared across return peers in a layer. The decoder knows the fixed model architecture, number of records and installed table.
5. Reproduce the measured entropy and emitted lengths with [entropy.py](entropy.py) and [rans.cpp](rans.cpp). A separate implementation, [fixed_wire.cpp](fixed_wire.cpp), emits and frames real E2 payloads. Its parser reads the flat byte buffer, validates lengths and padding, and restores the four-bit indices with the recipient's installed table. The recipient multiplies signed indices by the preregistered step in FP32, then adds its local FP32 prediction. [Python binding](fixed.py)
6. Verify the reference, emitter and independent parser agree on all 2,560 sampled real fixed-step records. The audit also rejects truncated transfers and corrupted format identifiers. The archived development code sample contains the first 32 remote messages per layer/condition. The complete reference encoded and decoded every coordinate in the development screen. [Independent audit](audit.py) and [audit results](results/entropy_audit.json)

7. A fit-only replay recomputes every signed fixed-step decision with NumPy and each static frequency table using exact integer quotients and remainders. It independently reproduces 32 OLMoE and 48 Granite ordinary/predictive tables. A separate metadata comparison checks normalized titles and 32-token spans across fitting, development and preallocated fresh inputs. [Split and calibration audit](separation.py) and [verified results](results/separation.json)

## Packet screen

[D] Entropy is the message-symbol-count-weighted mean of per-layer development entropies in bits per coordinate. Each static coder uses its own per-layer fitting histogram with 10-bit frequency normalization. Two-leg totals charge dispatch, row headers, transmitted expert IDs and gates, return scale metadata, rANS lengths and states, emitted bytes, padding, and all coding tables reinstalled on 56 links on each of three forwards. These are matched, fixed capture inputs. Live trajectory scores and bytes are separate.

| Model | Return stream | Entropy | Actual rANS total bytes | Fixed-width fitted total bytes | Total saving |
|---|---|---:|---:|---:|---:|
| OLMoE | Ordinary fitted | 3.763 | 24,109,443 | 24,407,775 | 1.22% |
| OLMoE | Predictive fitted (E1) | 3.757 | 24,097,287 | 24,407,775 | 1.27% |
| OLMoE | Ordinary fixed step | 2.279 | 20,337,543 | 24,407,775 | 16.68% |
| OLMoE | Predictive fixed step (E2) | 2.663 | 21,066,795 | 24,407,775 | 13.69% |
| Granite | Ordinary fitted | 3.761 | 18,864,465 | 18,983,769 | 0.63% |
| Granite | Predictive fitted (E1) | 3.751 | 18,850,833 | 18,983,769 | 0.70% |
| Granite | Ordinary fixed step | 2.257 | 15,937,821 | 18,983,769 | 16.05% |
| Granite | Predictive fixed step (E2) | 2.354 | 16,080,429 | 18,983,769 | 15.29% |

[D] Omitting table reinstallation would raise predictive E1 savings to 1.62% and 1.38%, respectively. E1 failed its 10% total-byte gate even under this ideal amortization. Fixed steps helped compressibility, but increased predictive reconstruction SSE divided by innovation energy from 0.00854 to 0.05572 on OLMoE and from 0.00838 to 0.08542 on Granite. E2 therefore advanced to a live development NLL comparison and a separate Metal timing check. The packet-only ordinary modes are diagnostics. [OLMoE statistics](results/olmoe_development_design.json) and [Granite statistics](results/granite_development_design.json)

## Live development results

[D] Each row covers the same twelve articles within its model. Bytes are both physical application legs relative to live joint FP8. Lower mean next-token NLL is better. These are candidate-selection measurements.

| Arm | OLMoE NLL | OLMoE bytes / primary | Granite NLL | Granite bytes / primary |
|---|---:|---:|---:|---:|
| Joint FP8 | 3.32145 | 100.00% | 2.98272 | 100.00% |
| Uniform FP8 dispatch, ordinary fitted four-bit return | 3.34498 | 77.85% | 3.01481 | 78.09% |
| Uniform FP8 dispatch, shared32 fitted four-bit return | 3.32537 | 77.95% | 2.99097 | 78.07% |
| E2, shared32 fixed-step rANS | 4.19802 | 66.42% | 3.79804 | 65.91% |
| A1, ordinary adaptive returns | 3.32927 | 88.72% | 2.98191 | 88.87% |
| A2, ordinary adaptive both legs | 3.33214 | 88.99% | 2.99638 | 88.82% |
| A3, tighter ordinary adaptive both legs | 3.33605 | 81.87% | 2.99878 | 81.56% |
| S1, mixed precision and selective shared32 | 3.33830 | 87.77% | 3.00728 | 88.81% |
| S2, uniform fit4 with selective shared32 | 3.33686 | 77.88% | 2.99505 | 78.06% |
| R1, mixed precision and selective route mean | 3.31765 | 87.73% | 2.99638 (A2 alias) | 88.82% |

[D] Full live E2 reduced bytes against the uncoded shared32 fitted-four codec by 14.80% on OLMoE and 15.58% on Granite, including 96,768 and 145,152 bytes of table installations, respectively. For each four-article batch, each of 56 directed links receives a 32-byte histogram and a 4-byte step per layer. The 2,016-byte setup is divided among its four articles, giving 504 bytes per article/layer and an exactly preserved batch total. Charging zero setup would yield 14.86% and 15.68% savings. Its dev next-token loss increased by 0.87264 and 0.80707 nat/token, respectively. The all-layer, device-timed E2-minus-fitted median differences at 1,024 returns were +1,858 and +983 µs. E2 failed the live quality and latency gates on both models. [Exact live byte audit](results/live_entropy_accounting.json) and [Metal gate](../metal/entropy_gate.json)

[D] At rank 32, a shared predictor evaluates two width-by-rank maps per remote message and one rank-by-rank map per active expert slot, on both endpoints. The reported multiply-accumulate estimate is twice (2 × width × 32 × predicted messages + 32² × predicted expert slots). Each arm's reference applies the same predictor to all of that arm's realized messages and slots. Elementwise bias and gate operations, memory traffic, kernel launch and communication are outside this count. The measured GPU time is reported separately.

| Model | Arm | Active prediction layers | Predicted / total live messages | Shared matrix MACs removed | Same-geometry gain retained |
|---|---|---:|---:|---:|---:|
| OLMoE | S1 | 5/16 | 13,663 / 44,444 | 69.25% | different precision schedule |
| OLMoE | S2 | 4/16 | 10,923 / 44,448 | 75.42% | 41.40% |
| Granite | S1 | 2/24 | 7,200 / 86,174 | 91.65% | different precision schedule |
| Granite | S2 | 2/24 | 7,214 / 86,157 | 91.63% | 82.90% |

[D] S2 gain retention divides the ordinary-minus-S2 NLL difference by the ordinary-minus-dense-shared32 difference on the same dataset. The denominators are 0.01961 and 0.02384 nat/token. The ratio is unstable on twelve development articles. S1 changes precision and predictor placement together. Its difference from uniform ordinary quantization combines both effects. [OLMoE live measurements](results/olmoe_development_summary.json) and [Granite live measurements](results/granite_development_summary.json)

[D] The measured layer-5 mixed-schedule cost estimates triggered R1. For OLMoE, estimated selective-shared S1/S2 device times were 1,642/1,620 µs compared with 1,038 µs for joint FP8. Corresponding Granite estimates were 680/740 µs versus 553 µs. R1 selected the route-only expert mean on OLMoE layers 0, 4 and 15 (zero-based). On Granite no route-only layer met the registered gain threshold, so R1 duplicates A2 exactly. Each model used at most eight development identifiers, and no discarded identifier was refilled. On these articles OLMoE R1 and Granite A1 had the lowest development NLL among byte-eligible candidates. Granite A1 performs ordinary transport throughout, so its matched-ordinary difference is identically zero. Fresh results and the preregistered uncertainty intervals determine the claims. [OLMoE R1 schedule](results/olmoe_R1.json), [Granite R1 alias](results/granite_development_design.json), and [Metal cost estimates](../metal/results/screen)

## Reproduction from the repository root

Install the pinned project Python environment and C++17 compiler. The diagnostic uses the existing local BF16 checkpoints, fitted predictor factors and historical capture archives. It maps only the selected expert's weight tensors. The local Mac workflow wraps long commands in `caffeinate -i`. Use the same Python environment and replace the Mac-only assertion wrapper on other platforms.

```sh
export PYTHONDONTWRITEBYTECODE=1
python -B phase8/schedules/diagnose.py olmoe granite
python -B phase8/schedules/tables.py olmoe granite
python -B phase8/schedules/audit.py
python -B phase8/schedules/separation.py
python -B phase8/schedules/policies.py olmoe phase8/codec/results/baselines/olmoe
python -B phase8/schedules/policies.py granite phase8/codec/results/baselines/granite
python -B phase8/schedules/report.py
python -B phase8/schedules/wire_accounting.py
```

[F] The `policies.py` commands require all three matching four-article live development baseline batches, and `report.py` requires the subsequent candidate batches. The per-layer array files are deterministic restart points. To regenerate from scratch, run in a separate working copy with empty Phase 8 output directories. The source archives and pretrained weights are inputs under the original project's cache directories. Model checkpoints are pinned in the main release. No additional development trials can be inserted after the frozen election. [Master protocol](../design/PROTOCOL.md)
