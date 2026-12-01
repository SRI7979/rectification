# FP8 dispatch, endpoint mismatch and router side information

[F] These are development diagnostics. OLMoE used twelve disjoint-from-fit development windows, 64 tokens per article. The Granite transfer used the same twelve texts retokenized with its own tokenizer and capped at 64 tokens. Each experiment used eight virtual expert ranks on one M4 CPU. Article-level paired 95% intervals use 16,000 bootstrap draws without multiplicity correction. The upper 2% BF16 margin decision belongs to the separate frozen confirmation. [Protocol and prespecified candidates](PROTOCOL.md)

## OLMoE full-model development

[E] All 20 paths and 564 next-token targets are included. Costs sum actual serialized application records over observed routes, including metadata. Transport alignment and count exchanges would depend on the physical collective. The oracle consumes additional untransmitted features and has no deployable byte budget.

| Path | PPL | Top-1 | Logit RMSE | Changed routes | Dispatch KiB/target | Return KiB/target | Total KiB/target |
|---|---|---|---|---|---|---|---|
| Native BF16 | 27.526 | 41.67% | 0.000 | 0.00% | — | — | — |
| BF16 / grouped BF16 | 27.621 | 41.13% | 0.100 | 5.62% | 316.8 | 316.4 | 633.2 |
| BF16 / rotated ordinary 2-bit | 30.861 | 39.89% | 0.851 | 44.38% | 316.9 | 60.4 | 377.2 |
| BF16 / fitted ordinary 2-bit | 33.101 | 39.36% | 0.926 | 45.61% | 316.5 | 60.3 | 376.8 |
| BF16 / fitted CR 2-bit | 30.465 | 39.89% | 0.706 | 40.34% | 316.6 | 60.3 | 376.8 |
| BF16 / fitted shared32 stateless | 30.052 | 39.72% | 0.727 | 43.00% | 316.7 | 60.3 | 377.0 |
| BF16 / predictive single | 29.325 | 39.18% | 0.606 | 38.11% | 316.8 | 60.3 | 377.1 |
| FP8 / grouped BF16 | 27.686 | 40.78% | 0.131 | 8.07% | 161.6 | 316.3 | 477.9 |
| FP8 / block FP8 | 27.701 | 41.67% | 0.158 | 10.15% | 161.7 | 161.3 | 323.0 |
| FP8 / rotated ordinary 2-bit | 30.472 | 39.54% | 0.868 | 45.16% | 161.6 | 60.3 | 221.9 |
| FP8 / fitted CR 2-bit | 29.612 | 39.89% | 0.723 | 41.36% | 161.5 | 60.3 | 221.8 |
| FP8 / predictive single, matched | 29.277 | 40.25% | 0.621 | 38.25% | 161.6 | 60.3 | 221.9 |
| FP8 / predictive single, original BF16 home | 28.948 | 40.60% | 0.605 | 38.10% | 161.7 | 60.3 | 222.0 |
| BF16 / BF16 products at owner | 28.770 | 40.07% | 0.609 | 38.90% | 317.0 | 60.4 | 377.4 |
| BF16 / BF16 products at both ends | 29.177 | 39.54% | 0.601 | 37.97% | 317.0 | 60.4 | 377.4 |
| BF16 / reverse-order owner | 28.520 | 40.25% | 0.604 | 38.45% | 316.7 | 60.3 | 377.0 |
| BF16 / owner +10% RMS intervention | 34.428 | 38.48% | 0.875 | 43.93% | 316.7 | 60.3 | 377.1 |
| Gate + local expert ID | 28.986 | 40.07% | 0.761 | 44.79% | 316.5 | 60.3 | 376.7 |
| Gate + eight transmitted router features | 28.642 | 40.78% | 0.756 | 43.77% | 317.7 | 60.3 | 378.0 |
| Gate + all router logits (oracle) | 30.674 | 42.02% | 0.743 | 43.74% | oracle | oracle | oracle |

| Left | Reference | ΔNLL [paired 95%] | Endpoint RMS / quantization RMS, left |
|---|---|---|---|
| FP8 / grouped BF16 | BF16 / grouped BF16 | +0.0023 [-0.0059, +0.0107] | — |
| FP8 / rotated ordinary 2-bit | BF16 / rotated ordinary 2-bit | -0.0127 [-0.0472, +0.0172] | 0.0000 |
| FP8 / fitted CR 2-bit | BF16 / fitted CR 2-bit | -0.0284 [-0.0735, +0.0144] | 0.0000 |
| FP8 / predictive single, matched | BF16 / predictive single | -0.0017 [-0.0381, +0.0323] | 0.0000 |
| FP8 / predictive single, matched | FP8 / rotated ordinary 2-bit | -0.0400 [-0.0904, +0.0081] | 0.0000 |
| FP8 / predictive single, original BF16 home | FP8 / predictive single, matched | -0.0113 [-0.0593, +0.0380] | 0.0078 |
| FP8 / block FP8 | FP8 / grouped BF16 | +0.0005 [-0.0080, +0.0093] | 0.0000 |
| FP8 / block FP8 | BF16 / predictive single | -0.0570 [-0.1019, -0.0127] | 0.0000 |
| FP8 / predictive single, matched | FP8 / block FP8 | +0.0553 [+0.0148, +0.0988] | 0.0000 |
| BF16 / BF16 products at owner | BF16 / predictive single | -0.0191 [-0.0438, +0.0052] | 0.0083 |
| BF16 / BF16 products at both ends | BF16 / predictive single | -0.0051 [-0.0471, +0.0328] | 0.0000 |
| BF16 / reverse-order owner | BF16 / predictive single | -0.0279 [-0.0567, +0.0011] | 0.0000 |
| BF16 / owner +10% RMS intervention | BF16 / predictive single | +0.1604 [+0.0996, +0.2154] | 0.4296 |
| Gate + local expert ID | BF16 / fitted shared32 stateless | -0.0361 [-0.0993, +0.0325] | 0.0000 |
| Gate + eight transmitted router features | Gate + local expert ID | -0.0119 [-0.0607, +0.0323] | 0.0000 |
| Gate + all router logits (oracle) | Gate + eight transmitted router features | +0.0685 [+0.0181, +0.1196] | 0.0000 |

[E] Joint FP8 dispatch and returns used 14.4% fewer serialized bytes per target than BF16 dispatch with predictive single-history. Its ΔNLL was -0.0570 [-0.1019, -0.0127] nat/token. With FP8 dispatch held constant, using predictive two-bit returns saved another 31.3% of the FP8/FP8 bytes and changed NLL by +0.0553 [+0.0148, +0.0988]. This comparison prices both legs; routing changes are reflected in the counts.

[F] The initial development protocol specified a 64-ID window. The scorer capped archived spans at 64; all 12 supplied OLMoE development spans have 48 tokens. This gives 564 targets (12 × 47). All reported losses and paired intervals use the actual article lengths. The fresh study has its own 64-token inputs. [Original development spans](../../phase4/results/dev.json)

[E] Paid router features improved the local gate predictor’s point PPL. The paired development interval for the incremental gain includes zero. The all-logit oracle had worse NLL than the paid predictor despite lower fixed-trace reconstruction SSE; it is an information relaxation, with no guarantee that its fitted MSE estimator minimizes NLL. The controlled 10%-RMS owner disturbance hurt NLL. The other arithmetic perturbations had smaller endpoint RMS and inconclusive loss comparisons. A small matched-data panel cannot validate endpoint mismatch as a serving optimization.

[E] Exploratory depth breakdown. Each cell divides the RMS sender–owner mismatch by RMS quantization innovation on the same candidate trajectory and depth quartile. A relatively large early mismatch can be obscured in the whole-model energy ratio. These diagnostics cannot attribute a downstream route change to a particular layer.

| Owner arithmetic | First quarter | Second | Third | Final quarter |
|---|---|---|---|---|
| FP8 / predictive single, original BF16 home | 0.0566 | 0.00852 | 0.00435 | 0.00734 |
| BF16 / BF16 products at owner | 0.118 | 0.0127 | 0.00605 | 0.00445 |
| BF16 / BF16 products at both ends | 0 | 0 | 0 | 0 |
| BF16 / reverse-order owner | 3.67e-05 | 1.82e-06 | 9.55e-07 | 1.17e-06 |
| BF16 / owner +10% RMS intervention | 6.45 | 0.339 | 0.241 | 0.205 |

## Granite full-model development

[E] All 11 paths and 709 next-token targets are included. Costs sum actual serialized application records over observed routes, including metadata. Transport alignment and count exchanges would depend on the physical collective. The oracle consumes additional untransmitted features and has no deployable byte budget.

| Path | PPL | Top-1 | Logit RMSE | Changed routes | Dispatch KiB/target | Return KiB/target | Total KiB/target |
|---|---|---|---|---|---|---|---|
| Native BF16 | 19.655 | 44.29% | 0.000 | 0.00% | — | — | — |
| BF16 / grouped BF16 | 19.715 | 44.57% | 0.112 | 4.50% | 245.5 | 245.0 | 490.4 |
| BF16 / rotated ordinary 2-bit | 26.120 | 39.21% | 1.095 | 49.15% | 245.8 | 47.5 | 293.3 |
| BF16 / fitted CR 2-bit | 24.210 | 41.75% | 1.251 | 56.40% | 245.7 | 47.5 | 293.2 |
| BF16 / predictive single | 22.942 | 41.18% | 1.006 | 50.21% | 245.9 | 47.6 | 293.5 |
| FP8 / grouped BF16 | 19.767 | 44.29% | 0.180 | 7.98% | 125.9 | 245.1 | 371.0 |
| FP8 / block FP8 | 19.741 | 44.29% | 0.210 | 9.02% | 125.8 | 125.3 | 251.2 |
| FP8 / rotated ordinary 2-bit | 26.005 | 39.63% | 1.112 | 49.14% | 125.9 | 47.5 | 173.4 |
| FP8 / fitted CR 2-bit | 24.359 | 40.62% | 1.251 | 56.87% | 126.1 | 47.6 | 173.7 |
| FP8 / predictive single, matched | 22.811 | 41.47% | 0.978 | 49.88% | 125.8 | 47.5 | 173.3 |
| FP8 / predictive single, original BF16 home | 23.546 | 41.75% | 0.982 | 49.94% | 126.1 | 47.6 | 173.7 |

| Left | Reference | ΔNLL [paired 95%] | Endpoint RMS / quantization RMS, left |
|---|---|---|---|
| FP8 / grouped BF16 | BF16 / grouped BF16 | +0.0026 [-0.0073, +0.0120] | — |
| FP8 / rotated ordinary 2-bit | BF16 / rotated ordinary 2-bit | -0.0044 [-0.0297, +0.0218] | 0.0000 |
| FP8 / fitted CR 2-bit | BF16 / fitted CR 2-bit | +0.0061 [-0.0815, +0.1039] | 0.0000 |
| FP8 / predictive single, matched | BF16 / predictive single | -0.0057 [-0.0657, +0.0535] | 0.0000 |
| FP8 / predictive single, matched | FP8 / rotated ordinary 2-bit | -0.1310 [-0.1815, -0.0741] | 0.0000 |
| FP8 / predictive single, original BF16 home | FP8 / predictive single, matched | +0.0317 [-0.0237, +0.0953] | 0.0383 |
| FP8 / block FP8 | FP8 / grouped BF16 | -0.0013 [-0.0134, +0.0100] | 0.0000 |
| FP8 / block FP8 | BF16 / predictive single | -0.1503 [-0.2576, -0.0453] | 0.0000 |
| FP8 / predictive single, matched | FP8 / block FP8 | +0.1445 [+0.0906, +0.2040] | 0.0000 |

[E] Joint FP8 dispatch and returns used 14.4% fewer serialized bytes per target than BF16 dispatch with predictive single-history. Its ΔNLL was -0.1503 [-0.2576, -0.0453] nat/token. With FP8 dispatch held constant, using predictive two-bit returns saved another 31.0% of the FP8/FP8 bytes and changed NLL by +0.1445 [+0.0906, +0.2040]. This comparison prices both legs; routing changes are reflected in the counts.

[E] Exploratory depth breakdown. Each cell divides the RMS sender–owner mismatch by RMS quantization innovation on the same candidate trajectory and depth quartile. A relatively large early mismatch can be obscured in the whole-model energy ratio. These diagnostics cannot attribute a downstream route change to a particular layer.

| Owner arithmetic | First quarter | Second | Third | Final quarter |
|---|---|---|---|---|
| FP8 / predictive single, original BF16 home | 0.191 | 0.00747 | 0.00817 | 0.0105 |

## Fixed-trajectory attribution

[E] On the same captured grouped-BF16 expert returns, all router predictors lowered aggregate reconstruction error relative to ordinary fitted coding. All three also raised the mean per-message relative error. This gives extra weight to low-energy messages. Of these five configurations, frozen shared32 had the lowest aggregate error. The paid latent adds 16 bytes per destination on every active remote token. Additional-logit oracle traffic is uncharged and nondeployable.

| Source | Messages | Residual/source energy | Reconstruction SSE/source | Mean per-message relative SSE | Dispatch MiB |
|---|---|---|---|---|---|
| BF16 / fitted ordinary 2-bit | 44,445 | 1.0000 | 0.0558 | 0.1146 | 174.48 |
| BF16 / fitted shared32 stateless | 44,445 | 0.3291 | 0.0383 | 0.1144 | 174.48 |
| Gate + local expert ID | 44,445 | 0.3612 | 0.0422 | 0.1239 | 174.48 |
| Gate + eight transmitted router features | 44,445 | 0.3496 | 0.0409 | 0.1235 | 175.15 |
| Gate + all router logits (oracle) | 44,445 | 0.3381 | 0.0395 | 0.1198 | oracle |

## Predictor storage and arithmetic

[D] Required BF16 predictor tensors per complete OLMoE endpoint replica are listed below. The current reference loader caching all three router variants loads 5.74 MiB of tensor data. FP32 working copies and dispatch records add memory. Each routing-feature expansion costs approximately M×8×2,048 MACs per endpoint for M returned groups. Per expert slot add 8×F coefficient MACs (F=1, 9 or 65) and the gate-weighted latent and full-width bias. Paid features add 64×8 PCA MACs per participating token at the home. Original shared32 uses a 2,048×32 input projection as well as its 32×2,048 expansion.

| Representation | Required bytes per replica | MiB over eight replicas | Extra dispatch B/return |
|---|---|---|---|
| route | 4,751,360 | 36.25 | 0 |
| paid | 4,900,864 | 37.39 | 16 |
| oracle | 5,799,936 | 44.25 | oracle |
| shared32 | 10,485,760 | 80.00 | 0 |

## CPU overhead attribution

[E] A single CPU thread measured the block-FP8 pack, independent sender unpack, owner reconstruction, paid feature projection and two separate endpoint predictors on layer-5 development inputs. Each cell has three warmups and twelve interleaved repetitions with a seeded randomized order. Host load varies. Owner FP8 encode/decode here reuses one reconstruction per participating home token, while the parity-instrumented model runner recomputes per active sender bucket. The oracle prediction timing excludes sending its full router logits. [Raw component timings](results/timing.json)

| Returns | Measured component | Median µs | p95 µs |
|---|---|---|---|
| 8 | bf16_none_two_predictions | 10.5 | 15.2 |
| 8 | bf16_route_two_predictions | 380.5 | 803.4 |
| 8 | bf16_paid_two_predictions | 387.5 | 872.1 |
| 8 | bf16_oracle_two_predictions | 733.2 | 851.4 |
| 8 | bf16_shared32_two_predictions | 1224.3 | 2262.7 |
| 8 | bf16_pack | 63.2 | 426.6 |
| 8 | bf16_sender_unpack | 125.2 | 318.6 |
| 8 | fp8_shared32_two_predictions | 1405.7 | 3016.5 |
| 8 | fp8_pack | 228.9 | 541.2 |
| 8 | fp8_sender_unpack | 171.9 | 381.5 |
| 8 | fp8_home_encode_decode_per_active_token | 101.3 | 169.1 |
| 8 | paid_router_latent_at_home | 12.2 | 41.2 |
| 96 | bf16_none_two_predictions | 37.9 | 158.4 |
| 96 | bf16_route_two_predictions | 1723.5 | 3569.9 |
| 96 | bf16_paid_two_predictions | 1740.8 | 4626.4 |
| 96 | bf16_oracle_two_predictions | 2135.0 | 3965.5 |
| 96 | bf16_shared32_two_predictions | 7542.9 | 17388.3 |
| 96 | bf16_pack | 163.0 | 432.4 |
| 96 | bf16_sender_unpack | 192.0 | 320.8 |
| 96 | fp8_shared32_two_predictions | 5995.5 | 10059.7 |
| 96 | fp8_pack | 1009.7 | 2101.6 |
| 96 | fp8_sender_unpack | 468.4 | 688.7 |
| 96 | fp8_home_encode_decode_per_active_token | 295.3 | 681.7 |
| 96 | paid_router_latent_at_home | 18.0 | 25.9 |
| 1024 | bf16_none_two_predictions | 298.4 | 911.2 |
| 1024 | bf16_route_two_predictions | 15953.3 | 24426.6 |
| 1024 | bf16_paid_two_predictions | 18290.6 | 27024.0 |
| 1024 | bf16_oracle_two_predictions | 21077.2 | 31853.2 |
| 1024 | bf16_shared32_two_predictions | 37783.6 | 50629.2 |
| 1024 | bf16_pack | 436.2 | 1072.2 |
| 1024 | bf16_sender_unpack | 422.9 | 1328.1 |
| 1024 | fp8_shared32_two_predictions | 40714.8 | 51477.0 |
| 1024 | fp8_pack | 8594.8 | 11138.0 |
| 1024 | fp8_sender_unpack | 3035.8 | 4947.3 |
| 1024 | fp8_home_encode_decode_per_active_token | 2222.5 | 4871.7 |
| 1024 | paid_router_latent_at_home | 31.6 | 52.5 |

[E] At 96 captured returns the two endpoint predictors using local IDs and gates took 1.72 ms on one CPU thread. Shared32 took 7.54 ms. Their required BF16 parameter replicas occupy 4.53 and 10.00 MiB. The unaugmented route predictor warrants a matched future check if predictor installation or cost is binding. Its development loss interval against stateless shared32 includes zero, and paying 16 bytes per remote destination for router features has no established incremental quality benefit. None of these three candidates was promoted to the frozen high-rate study.

## Greedy stability

[E] Two OLMoE development prefixes of 24 tokens each generated four tokens. Each path fed back its own greedy choice. These diagnostics show changes to individual trajectories. Their sample size cannot establish population-level equivalence.

| Path | Matched native /8 | Matched BF16 predictive single /8 | Common prefix vs BF16 predictive per prompt |
|---|---|---|---|
| Native BF16 | 8 | 5 | [4, 1] |
| BF16 / grouped BF16 | 8 | 5 | [4, 1] |
| BF16 / predictive single | 5 | 8 | [4, 4] |
| FP8 / grouped BF16 | 8 | 5 | [4, 1] |
| FP8 / predictive single, matched | 7 | 5 | [4, 1] |
| FP8 / predictive single, original BF16 home | 4 | 2 | [0, 1] |
| BF16 / BF16 products at owner | 5 | 5 | [4, 1] |
| BF16 / reverse-order owner | 4 | 2 | [1, 1] |
| BF16 / owner +10% RMS intervention | 7 | 5 | [4, 1] |

[E] Changing only the FP8 predictive owner from a reconstructed dispatch to the original BF16 activation gave 5/8 matched token positions versus the consistent-input FP8 predictor. The two common-prefix lengths were [0, 4]. Relative to BF16 predictive single, reversing the owner’s FP32 reduction order matched 2/8 positions despite its very small immediate endpoint mismatch. These sequences illustrate sensitivity of greedy decoding.

### Granite transfer

[E] Two 24-token development prefixes were retokenized for Granite. Each path generated its own four greedy tokens per prompt, resetting the ledger before each full-prefix forward. The entries count exact token matches across the eight positions. [Full Granite sequences](results/granite-greedy.json)

| Path | Matched native /8 | Matched BF16 predictive /8 | Matched FP8 predictive /8 |
|---|---|---|---|
| Native BF16 | 8 | 5 | 4 |
| BF16 / grouped BF16 | 8 | 5 | 4 |
| BF16 / predictive single | 5 | 8 | 5 |
| FP8 / grouped BF16 | 8 | 5 | 4 |
| FP8 / block FP8 | 8 | 5 | 4 |
| FP8 / predictive single, matched | 4 | 5 | 8 |
| FP8 / predictive single, original BF16 home | 4 | 4 | 4 |

## Numerical and information contract

[F] For a group of 128 hidden channels, the FP8 format sends E4M3FN values and one FP16 absmax/448 scale. The encoder rounds the scale before assigning nearest FP8 codes and saturates at ±448. Zero blocks use unit scale. Each packed dispatch record has a 16-byte header, one uint8 expert ID and one BF16 gate for each local expert slot, and optional BF16 router features. Each active sender receives its own record. The home rank retains the original input for local experts. Remote expert MLPs use the activation decoded from their records. Local compensation state is indexed by token and sender, and a new state is created for every independent forward. [Sender protocol](protocol.py) · [Live layer](layer.py)

[D] With source y, predicted sender and receiver values pₛ,pᵣ, feedback f and u=y−pₛ+f, the reconstructed output minus the unquantized contribution is (Q(u)−u)+f+(pᵣ−pₛ). Endpoint disagreement adds directly at that layer. Its RMS relative to quantization innovation above is measured on each candidate’s actual route trajectory. End-to-end NLL can respond nonlinearly to route changes.

[F] The router-only model receives each sender’s selected local IDs and gates. One shared rank-eight output basis is reused from the historical fit. The paid model receives an additional eight BF16 PCA coordinates of all router logits. The oracle is granted full logits at both endpoints, outside the dispatch protocol. Predictions include the expert-specific conditional mean, gate weighting and a rank-eight response to the gate or other features. Per-expert intercepts, ridge weights, output basis and paid PCA factors all count toward static storage. A sender cannot reconstruct untransmitted full router logits using its received local IDs and gates alone.

[F] The full-model tests use real serialized arrays with independent decoders in one process. A separate two-process Gloo check transported the block-FP8 records over loopback with reordered and empty splits and checked the received activation, gates, expert IDs and packet digests. The same portable gate accepts NCCL on two NVIDIA devices. [Independent Gloo packet checks](results/transport-gloo.json) They measure logical application bytes and actual reference arithmetic. CPU measurements, simulated placement and program allocation under this adapter do not establish GPU-kernel speed or physical-network savings. [Rescoring and audit](verify.py) · [Independent fit](routefit.py) · [Development records](results)
