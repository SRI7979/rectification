# Predictive three- and four-bit communication

[F] Full pretrained models ran locally on CPU with ordinary downstream routing. The same BF16 dispatch semantics and grouped sender rounding apply to every compressed arm. Encoder packets contain their physical headers, values and scale/offset bytes. Sender-local histories reset on every forward pass. Both endpoints independently computed identical predictions for all recorded transmitted rows. Total communication combines serialized returns with calculated BF16 dispatch bytes. These observations contain no interconnect timing.

[F] Candidate selection used 12 development articles per model. The Phase 5 800-byte OLMoE three-bit reference and the higher-quality Phase 3 912-byte reference are both included. The group-32 fitted variants add metadata. Every model has one frozen primary at family-wise α=.05 across two architectures. Its one-sided 97.5% upper bound on excess NLL must be below ln(1.02), with prespecified paired-bootstrap sensitivity. Secondary intervals are nominal. [Protocol](PROTOCOL.md) · [Historical comparator](HISTORICAL_CONTROL.md) · [Freeze](results/freeze.json)

## OLMoE

[F] Selected **Fitted rotated stateless 3-bit** on development. The planned sample contained 208 independent articles. The planning alternative was 1% excess perplexity and the target power was 80%. Development influence SD for the selected arm was 0.0459 nat/token. The calculation yielded 170.2 articles before the 20% allowance and 96-article floor. Paired estimation weights individual predicted tokens, with articles as the independent resampling units.

### Development screening

| Method | Bytes/return | PPL | Excess NLL vs native |
|---|---|---|---|
| Wide-group dual 3-bit | 800 | 29.920 | +0.0834 [+0.0311, +0.1349] |
| Small-group fitted 3-bit | 1040 | 28.465 | +0.0335 [-0.0068, +0.0757] |
| Small-group fitted 4-bit | 1296 | 27.630 | +0.0037 [-0.0156, +0.0231] |
| Small-group fitted predictive single 3-bit | 1040 | 27.865 | +0.0122 [-0.0079, +0.0312] |
| Small-group fitted predictive single 4-bit | 1296 | 27.714 | +0.0068 [-0.0046, +0.0176] |
| Native BF16 | — | 27.526 | +0.0000 [+0.0000, +0.0000] |
| Wide-group ordinary 3-bit | 800 | 32.114 | +0.1542 [+0.0847, +0.2233] |
| Phase 3 fitted rotated 3-bit + dual | 912 | 29.112 | +0.0560 [+0.0249, +0.0892] |
| Phase 3 fitted rotated 3-bit | 912 | 30.163 | +0.0915 [+0.0365, +0.1460] |
| Fitted rotated predictive single 3-bit | 912 | 28.555 | +0.0367 [+0.0127, +0.0617] |
| Fitted rotated stateless 3-bit | 912 | 27.689 | +0.0059 [-0.0199, +0.0298] |
| Phase 3 fitted rotated 3-bit + CR | 912 | 28.453 | +0.0331 [-0.0060, +0.0647] |
| Wide-group predictive single 3-bit | 800 | 29.533 | +0.0704 [+0.0358, +0.1053] |
| Wide-group stateless predictive 3-bit | 800 | 29.403 | +0.0659 [+0.0140, +0.1192] |
| Wide-group CR 3-bit | 800 | 30.410 | +0.0996 [+0.0259, +0.1729] |

### Frozen confirmation

| Method | B/return | PPL | Accuracy | Logit RMSE | Changed route sets | Return KiB/target | Both legs KiB/target |
|---|---|---|---|---|---|---|---|
| Native BF16 | — | 20.869 | 43.84% | 0.000 | 0.00% | — | — |
| Fitted rotated stateless 3-bit | 912 | 21.300 | 43.48% | 0.436 | 27.50% | 69.603 | 383.762 |
| Phase 3 fitted rotated 3-bit | 912 | 22.256 | 43.27% | 0.557 | 30.57% | 69.614 | 383.823 |
| Wide-group CR 3-bit | 800 | 22.425 | 42.48% | 0.634 | 38.41% | 61.067 | 375.283 |
| Wide-group predictive single 3-bit | 800 | 22.053 | 43.06% | 0.546 | 35.06% | 61.047 | 375.164 |
| Rotated ordinary 2-bit | 784 | 24.093 | 41.83% | 0.840 | 44.94% | 59.860 | 374.155 |
| Frozen predictive 2-bit | 784 | 21.963 | 43.11% | 0.618 | 38.84% | 59.840 | 374.026 |
| Phase 3 fitted rotated 3-bit + CR | 912 | 21.407 | 43.44% | 0.406 | 26.42% | 69.609 | 383.791 |
| Small-group fitted predictive single 4-bit | 1296 | 20.906 | 44.15% | 0.197 | 13.49% | 98.925 | 413.132 |
| Small-group fitted 4-bit | 1296 | 21.086 | 43.92% | 0.283 | 16.90% | 98.909 | 413.066 |

[E] The frozen primary missed the 2% noninferiority test on 13,104 targets. Its perplexity ratio to native was 1.0206. Excess loss was +0.02044 nat/token, upper t bound +0.02746 and upper bootstrap bound +0.02724 against a margin of 0.01980.

[E] Primary minus its matched ordinary codec had ΔNLL -0.0439 [-0.0533, -0.0342]. Primary minus Phase 3 rotated fitted temporal CR had ΔNLL -0.0050 [-0.0133, +0.0033]. Point frontier rankings depend on the bytes counted and on sampling variation. [Full absolute and paired estimates](results/olmoe/confirmation_summary.json) · [Development estimates](results/olmoe/dev_summary.json)

### Prespecified secondary margin checks

[F] This separate four-endpoint family applies one-sided 98.75% upper bounds per model and rate, with an upper bootstrap sensitivity check. The sample-size calculation targeted the original primary. Each prespecified family controls its own error rate. Claims pooled across both families would require a separate multiplicity argument.

| Rate | Selected predictor | Excess NLL | Upper t | Upper bootstrap | 2% margin |
|---|---|---|---|---|---|
| three | Fitted rotated stateless 3-bit | +0.02044 | +0.02848 | +0.02825 | Missed |
| four | Small-group fitted predictive single 4-bit | +0.00175 | +0.00519 | +0.00522 | Passed |

### Predictive and ordinary paths at the same return size

[E] These descriptive paired intervals resample articles at nominal 95% coverage. Negative changes in NLL favor the predictive path. Single-history arms change both prediction and feedback. At two bits the arms also use different quantizers. The matched higher-rate pairs use the same quantizer, and the OLMoE stateless three-bit pair isolates prediction at that rate. Live routes determine the number of messages for each method.

| Predictive codec | Ordinary comparator | B/return | ΔNLL [95%] | ΔPPL, % [95%] |
|---|---|---|---|---|
| Frozen predictive 2-bit | Rotated ordinary 2-bit | 784 | -0.0926 [-0.1057, -0.0792] | -8.8428 [-10.0321, -7.6151] |
| Fitted rotated stateless 3-bit | Phase 3 fitted rotated 3-bit | 912 | -0.0439 [-0.0533, -0.0342] | -4.2934 [-5.1867, -3.3642] |
| Small-group fitted predictive single 4-bit | Small-group fitted 4-bit | 1296 | -0.0086 [-0.0134, -0.0037] | -0.8535 [-1.3273, -0.3712] |

### What the wire and state cost

[D] For each predictive path, the BF16 cost reference uses the same route counts, sender-group headers and dispatch metadata. BF16 return substitution isolates the format cost. An actual grouped-BF16 trajectory may route differently. The q8 history allocation excludes home pairs and includes its scales. Predictor bytes describe a complete calibrated replica per rank. Wire traffic omits physical collective and link framing.

| Method | Code / fit / header B | Return savings | Both legs savings | History B/padded position | Predictor MiB/rank |
|---|---|---|---|---|---|
| Fitted rotated stateless 3-bit | 768 / 128 / 16 | 77.8% | 38.9% | 0 | 10.0 |
| Frozen predictive 2-bit | 512 / 256 / 16 | 80.9% | 40.4% | 14,784 | 10.0 |
| Small-group fitted predictive single 4-bit | 1024 / 256 / 16 | 68.5% | 34.2% | 14,784 | 10.0 |

## Granite

[F] Selected **Small-group fitted predictive single 4-bit** on development. The planned sample contained 96 independent articles. The planning alternative was 1% excess perplexity and the target power was 80%. Development influence SD for the selected arm was 0.0273 nat/token. The calculation yielded 60.3 articles before the 20% allowance and 96-article floor. Paired estimation weights individual predicted tokens, with articles as the independent resampling units.

### Development screening

| Method | Bytes/return | PPL | Excess NLL vs native |
|---|---|---|---|
| Wide-group dual 3-bit | 408 | 23.567 | +0.1959 [+0.1102, +0.2732] |
| Small-group fitted 3-bit | 528 | 21.219 | +0.0910 [+0.0442, +0.1446] |
| Small-group fitted 4-bit | 656 | 19.720 | +0.0177 [-0.0000, +0.0382] |
| Small-group fitted predictive single 3-bit | 528 | 19.908 | +0.0272 [-0.0197, +0.0644] |
| Small-group fitted predictive single 4-bit | 656 | 19.512 | +0.0071 [-0.0081, +0.0214] |
| Native BF16 | — | 19.374 | +0.0000 [+0.0000, +0.0000] |
| Wide-group ordinary 3-bit | 408 | 24.623 | +0.2398 [+0.1600, +0.3047] |
| Phase 3 fitted rotated 3-bit + dual | 464 | 20.064 | +0.0350 [-0.0186, +0.0833] |
| Phase 3 fitted rotated 3-bit | 464 | 21.011 | +0.0811 [+0.0433, +0.1192] |
| Fitted rotated predictive single 3-bit | 464 | 20.480 | +0.0555 [+0.0211, +0.0959] |
| Fitted rotated stateless 3-bit | 464 | 20.330 | +0.0482 [+0.0088, +0.0915] |
| Phase 3 fitted rotated 3-bit + CR | 464 | 20.523 | +0.0576 [+0.0099, +0.0959] |
| Wide-group predictive single 3-bit | 408 | 21.437 | +0.1012 [+0.0414, +0.1602] |
| Wide-group stateless predictive 3-bit | 408 | 23.469 | +0.1917 [+0.1273, +0.2686] |
| Wide-group CR 3-bit | 408 | 23.575 | +0.1963 [+0.1398, +0.2519] |

### Frozen confirmation

| Method | B/return | PPL | Accuracy | Logit RMSE | Changed route sets | Return KiB/target | Both legs KiB/target |
|---|---|---|---|---|---|---|---|
| Native BF16 | — | 16.472 | 46.36% | 0.000 | 0.00% | — | — |
| Small-group fitted predictive single 4-bit | 656 | 16.575 | 46.20% | 0.296 | 15.94% | 77.549 | 322.042 |
| Small-group fitted 4-bit | 656 | 16.922 | 45.65% | 0.380 | 16.94% | 77.551 | 322.052 |
| Wide-group CR 3-bit | 408 | 19.460 | 43.12% | 1.050 | 50.46% | 48.263 | 292.916 |
| Wide-group predictive single 3-bit | 408 | 18.222 | 43.68% | 0.899 | 45.02% | 48.245 | 292.807 |
| Rotated ordinary 2-bit | 400 | 20.395 | 42.49% | 1.139 | 50.04% | 47.354 | 292.196 |
| Frozen predictive 2-bit | 400 | 18.895 | 43.68% | 1.038 | 50.39% | 47.303 | 291.882 |
| Phase 3 fitted rotated 3-bit | 464 | 17.670 | 44.79% | 0.718 | 31.70% | 54.872 | 299.459 |
| Phase 3 fitted rotated 3-bit + CR | 464 | 17.249 | 45.20% | 0.665 | 34.64% | 54.860 | 299.393 |
| Small-group fitted predictive single 3-bit | 528 | 17.077 | 45.49% | 0.521 | 28.44% | 62.415 | 306.899 |
| Small-group fitted 3-bit | 528 | 17.589 | 45.47% | 0.702 | 29.60% | 62.425 | 306.950 |

[E] The frozen primary passed the 2% noninferiority test on 7,578 targets. Its perplexity ratio to native was 1.0062. Excess loss was +0.00622 nat/token, upper t bound +0.01164 and upper bootstrap bound +0.01158 against a margin of 0.01980.

[E] Primary minus its matched ordinary codec had ΔNLL -0.0207 [-0.0285, -0.0130]. Primary minus Phase 3 rotated fitted temporal CR had ΔNLL -0.0399 [-0.0542, -0.0256]. Point frontier rankings depend on the bytes counted and on sampling variation. [Full absolute and paired estimates](results/granite/confirmation_summary.json) · [Development estimates](results/granite/dev_summary.json)

### Prespecified secondary margin checks

[F] This separate four-endpoint family applies one-sided 98.75% upper bounds per model and rate, with an upper bootstrap sensitivity check. The sample-size calculation targeted the original primary. Each prespecified family controls its own error rate. Claims pooled across both families would require a separate multiplicity argument.

| Rate | Selected predictor | Excess NLL | Upper t | Upper bootstrap | 2% margin |
|---|---|---|---|---|---|
| three | Small-group fitted predictive single 3-bit | +0.03607 | +0.05215 | +0.05215 | Missed |
| four | Small-group fitted predictive single 4-bit | +0.00622 | +0.01244 | +0.01231 | Passed |

### Predictive and ordinary paths at the same return size

[E] These descriptive paired intervals resample articles at nominal 95% coverage. Negative changes in NLL favor the predictive path. Single-history arms change both prediction and feedback. At two bits the arms also use different quantizers. The matched higher-rate pairs use the same quantizer, and the OLMoE stateless three-bit pair isolates prediction at that rate. Live routes determine the number of messages for each method.

| Predictive codec | Ordinary comparator | B/return | ΔNLL [95%] | ΔPPL, % [95%] |
|---|---|---|---|---|
| Frozen predictive 2-bit | Rotated ordinary 2-bit | 400 | -0.0764 [-0.0991, -0.0537] | -7.3528 [-9.4339, -5.2322] |
| Small-group fitted predictive single 3-bit | Small-group fitted 3-bit | 528 | -0.0295 [-0.0473, -0.0124] | -2.9112 [-4.6219, -1.2353] |
| Small-group fitted predictive single 4-bit | Small-group fitted 4-bit | 656 | -0.0207 [-0.0285, -0.0130] | -2.0513 [-2.8125, -1.2872] |

### What the wire and state cost

[D] For each predictive path, the BF16 cost reference uses the same route counts, sender-group headers and dispatch metadata. BF16 return substitution isolates the format cost. An actual grouped-BF16 trajectory may route differently. The q8 history allocation excludes home pairs and includes its scales. Predictor bytes describe a complete calibrated replica per rank. Wire traffic omits physical collective and link framing.

| Method | Code / fit / header B | Return savings | Both legs savings | History B/padded position | Predictor MiB/rank |
|---|---|---|---|---|---|
| Small-group fitted predictive single 4-bit | 512 / 128 / 16 | 68.2% | 34.1% | 7,392 | 6.0 |
| Frozen predictive 2-bit | 256 / 128 / 16 | 80.6% | 40.3% | 7,392 | 6.0 |
| Small-group fitted predictive single 3-bit | 384 / 128 / 16 | 74.4% | 37.2% | 7,392 | 6.0 |

[F] The figure displays the observed compressed-candidate frontier and pointwise paired intervals. Native serves as quality reference. [Fresh quality versus bytes](results/quality_bytes.png) · [Scorer](run_quality.py) · [Sampling and test design](plan_quality.py)
