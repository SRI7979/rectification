# Terminal five-arm comparison on 488 common articles

[E] Five methods were scored on all 488 articles on both models. The following tables use those existing records. The NLL difference is the difference of summed causal losses divided by the common target count. Positive differences indicate higher loss. Application bytes include both communication legs, their headers, route metadata and scales, including traffic for the final unscored position. Logit RMS error uses all vocabulary entries at scored positions. Route changes count unequal unordered top-eight expert sets at every valid layer and position. The reference for logit and route changes is grouped BF16. [All metrics and source hashes](results/finalists.json) · [Source](finalists.py)

## OLMoE

[E] 488 paired articles and 30,744 scored targets.

| Method | NLL | PPL | Accuracy | Logit RMSE | Routes changed | Dispatch B/target | Return B/target | Total B/target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Grouped BF16 | 3.052541 | 21.169 | 43.47% | 0.0000 | 0.00% | 321,868.3 | 321,527.0 | 643,395.3 |
| Joint FP8 | 3.051927 | 21.156 | 43.49% | 0.1540 | 9.75% | 164,208.1 | 163,866.9 | 328,075.0 |
| Ordinary 4-bit | 3.075931 | 21.670 | 43.31% | 0.3551 | 20.35% | 164,208.7 | 91,315.4 | 255,524.1 |
| Prediction 4-bit | 3.058443 | 21.294 | 43.46% | 0.2659 | 17.93% | 164,212.8 | 91,317.7 | 255,530.6 |
| Prediction + feedback 4-bit | 3.056541 | 21.254 | 43.31% | 0.2299 | 16.13% | 164,212.6 | 91,317.6 | 255,530.2 |

| Left minus right | NLL difference [nominal 95% interval] | Total B/target difference [nominal 95% interval] |
|---|---:|---:|
| Prediction + feedback 4-bit − Prediction 4-bit | -0.001902 [-0.004667, +0.000805] | -0.4 [-43.6, +42.6] |
| Prediction 4-bit − Ordinary 4-bit | -0.017488 [-0.021462, -0.013473] | +6.5 [-46.2, +59.1] |
| Prediction + feedback 4-bit − Ordinary 4-bit | -0.019390 [-0.023224, -0.015561] | +6.1 [-44.7, +56.1] |
| Prediction 4-bit − Joint FP8 | +0.006515 [+0.003890, +0.009118] | -72,544.4 [-72,614.7, -72,474.1] |
| Prediction + feedback 4-bit − Joint FP8 | +0.004614 [+0.002056, +0.007078] | -72,544.8 [-72,614.5, -72,474.8] |

## Granite

[E] 488 paired articles and 38,004 scored targets.

| Method | NLL | PPL | Accuracy | Logit RMSE | Routes changed | Dispatch B/target | Return B/target | Total B/target |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Grouped BF16 | 2.851086 | 17.307 | 45.33% | 0.0000 | 0.00% | 250,533.6 | 250,023.1 | 500,556.7 |
| Joint FP8 | 2.853549 | 17.349 | 45.31% | 0.2001 | 9.23% | 128,428.2 | 127,917.7 | 256,345.9 |
| Ordinary 4-bit | 2.887255 | 17.944 | 45.00% | 0.5089 | 19.95% | 128,455.5 | 71,726.8 | 200,182.3 |
| Prediction 4-bit | 2.857232 | 17.413 | 45.11% | 0.3670 | 18.08% | 128,428.9 | 71,711.8 | 200,140.7 |
| Prediction + feedback 4-bit | 2.860212 | 17.465 | 45.27% | 0.3447 | 19.31% | 128,429.0 | 71,711.9 | 200,140.8 |

| Left minus right | NLL difference [nominal 95% interval] | Total B/target difference [nominal 95% interval] |
|---|---:|---:|
| Prediction + feedback 4-bit − Prediction 4-bit | +0.002980 [-0.000673, +0.006631] | +0.1 [-27.7, +27.6] |
| Prediction 4-bit − Ordinary 4-bit | -0.030024 [-0.034539, -0.025558] | -41.6 [-69.5, -14.2] |
| Prediction + feedback 4-bit − Ordinary 4-bit | -0.027043 [-0.031840, -0.022340] | -41.5 [-69.7, -13.1] |
| Prediction 4-bit − Joint FP8 | +0.003682 [-0.000129, +0.007247] | -56,205.2 [-56,244.1, -56,166.0] |
| Prediction + feedback 4-bit − Joint FP8 | +0.006663 [+0.003193, +0.010110] | -56,205.1 [-56,246.2, -56,164.0] |

[E] The extra NLL effect of feedback conditional on prediction was −0.001902 nat/target on OLMoE and +0.002980 on Granite. Both nominal intervals include zero. Both predictive methods improved NLL over the same-rate ordinary codec in the displayed article comparisons. These descriptive comparisons carry no familywise or interim-look adjustment. The 20,000 bootstrap draws resample entire paired titles, with the same resampled titles for both models. [Paired records](results/finalists.json)

[F] The registered four-bit sample size was 488 for OLMoE and 2,360 for Granite. At its fixed look, neither OLMoE predictive method established noninferiority to joint FP8 under the registered .00625 one-sided candidate-level α and the requirement that both t and bootstrap upper bounds clear log(1.005). The larger of the two bounds was 0.009941 for prediction and 0.007815 for prediction plus feedback, above the 0.004988 margin. The Granite four-bit observations at 488 are interim, and its remaining predictive arms stopped because both models had to qualify. Ordinary four-bit continued to supply matched control data after it lost eligibility as a candidate. The phase decision remains FAIL. [Registered decision](../design/looks/look00488.json) · [Protocol](../design/PROTOCOL.md)
