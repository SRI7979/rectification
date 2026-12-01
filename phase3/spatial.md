# What can spatial rounding change?

Changing a small fraction of legal 2-bit codes at one MoE return changed real next-token loss substantially when an oracle could see the targets. The sender-local router proxy gave opposite signs at layers 6 and 14. The gap between those results matters for deployment.

Two independent 16-token WikiText validation prefixes supplied 30 scored next tokens. Two earlier validation prefixes supplied calibration directions. Each experiment changes only the indicated MoE layer of native OLMoE. Other layers run their original BF16 operations. For the intervened layer we use eight virtual contiguous expert ranks, BF16-rounded gate-weighted sender sums and the frozen 784-byte 2-bit affine codec with groups of 32. The current router runs before the intervention. All subsequent routers run on the perturbed stream. The unmodified replayed suffix matched the actual native logits and every suffix router logit bit for bit. Nearest reconstructions matched the frozen v1 encoder exactly. The oracle searches the decoded legal levels without serializing each candidate. Its 784-byte figure follows from the fixed format. The later live-codec experiments serialize the packets. [Method and information constraints](spatial_math.md) · [Per-window, routing and error records](spatial_results/oracle.json)

| Encoder/intervention | Layer 6 NLL | Logit RMSE | Changed next top-8 sets /32 | Layer 14 NLL | Logit RMSE | Changed next top-8 sets /32 |
|---|---:|---:|---:|---:|---:|---:|
| Native BF16 | 4.5132 | 0 | 0 | 4.5132 | 0 | 0 |
| Grouped BF16 | 4.5166 | .0604 | 0 | 4.5144 | .0271 | 1 |
| Nearest affine | 4.4670 | .1875 | 7 | 4.5418 | .4277 | 7 |
| Count-matched random flips | 4.4472 | .2490 | 9 | 4.8961 | .9005 | 8 |
| Target-gradient oracle | 3.1571 | .6619 | 13 | 2.6315 | .9797 | 14 |
| Teacher-gradient oracle | 4.9910 | .6471 | 12 | 5.2605 | .7904 | 12 |
| Next-router-gradient oracle | 4.4441 | .2831 | 21 | 4.8206 | .8132 | 17 |
| Sender-local static router direction | 4.5021 | .2297 | 7 | 4.5122 | .4386 | 9 |
| Sender-local calibrated router direction | 4.4900 | .2194 | 8 | 4.5147 | .4312 | 9 |

All oracle and random proposals above allow at most one change per 32-channel group per message. The target-gradient oracle changed 9,408 of 323,584 codes at layer 6 and 9,152 of 307,200 at layer 14. Its exact NLL reductions against nearest were 1.310 and 1.910 nats, while its entire-vocabulary logits moved further from native. Ground-truth targets and suffix derivatives are unavailable to a deployed encoder. This constructed intervention can push probabilities *toward the observed answers*, including beyond native quality on these examples. It supplies neither an accuracy estimate for a deployable method nor a proven upper bound.

Taking many first-order proposals together can overshoot. The broad next-router-gradient update increased the actual next-router logit RMSE from .0587 to .3106 at layer 6 and .1457 to .6211 at layer 14. Each candidate was a legal wire code and the objective used a real derivative. Cross-sender interactions, curvature, receive-side BF16 casts, and later changes in routing all limit a first-order update.

The NLL gradient at nearest, dotted with the **actual BF16 change in the receiving stream**, predicted target-oracle reductions of 2.344 and 3.540 nats at layers 6 and 14. Actual reductions were 1.310 and 1.910. At layer 14 the same linearization predicted −0.144 nats for broad next-router flips and −0.102 for random flips. Observed differences were +0.279 and +0.354. For the smaller static and calibrated surrogate moves at layer 14, the predictions were −0.032 and −0.031 versus observed −0.030 and −0.027. The example shows how a sensitivity estimate can get both scale and sign wrong once many discrete errors move together.

## Trust region on the number of flips

A post-hoc diagnostic revisited layer 14 on the same development examples after the broad teacher- and router-directed moves overshot. The sender still has no access to the oracle's derivative. Within each packet we tried its one, four or sixteen most favorable legal adjacent flips by first-order score, then reran the entire final layer and actual language head. The teacher endpoint is the exact vocabulary KL $D_{KL}(p_{native}\|p_{candidate})$ in FP64. A standalone nearest-control lane matched the batched replay bitwise in all runs. The native reference and 150 sender packets were identical to the first experiment. [All 16 observations](spatial_results/trust.json)

| Development proposal | Flips across messages | Teacher KL | Next-router logit RMSE | Actual NLL |
|---|---:|---:|---:|---:|
| Nearest | 0 | .05065 | .14572 | 4.54176 |
| Teacher gradient, one/packet | 143 | .31032 | .32340 | 4.99470 |
| Teacher gradient, four/packet | 572 | .34330 | .32319 | 4.97851 |
| Teacher gradient, sixteen/packet | 2,288 | .35837 | .38154 | 5.06740 |
| Router gradient, one/packet | 150 | .28834 | .24116 | 4.85834 |
| Label gradient, one/packet | 143 | .41147 | .30857 | 4.81515 |
| Label gradient, sixteen/packet | 2,288 | .45393 | .38055 | 3.75659 |
| Random, one/packet | 143 | .05137 | .14612 | 4.54401 |
| Random, four/packet | 572 | .05161 | .14621 | 4.53552 |

Restricting the number of changed coordinates did not restore a teacher or router improvement on this sample. The smallest teacher proposal changed 143 out of 307,200 indices, yet increased actual KL by 0.260 nat/token. A random change with the same counts increased it by 0.00072. Label-informed changes reduced NLL at sixteen flips per packet and in the broad groupwise update. A count limit does not bound the channel step size or the sum across senders. Curvature, coupled sends and gate changes are candidate explanations. Their individual contributions were not isolated here. The follow-up teacher objective was differentiated in FP64, whereas the first teacher probe differentiated FP32 soft cross-entropy. These implementations can choose slightly different codes near gradient ties.

## What transfers to senders?

The fixed direction comes from a static next-router weight matrix. The calibrated direction includes a pullback through attention, normalization and residual addition from different development inputs. Their absolute cosine similarities were .920 and .987. The next router’s eighth/ninth expert margin is an outcome at a subsequent layer. At runtime the encoder sees neither that margin nor other senders' contributions. The measured Spearman correlation of the *current* raw-logit margin with the norm of the downstream NLL gradient was −.058 and −.024 across the 32 token positions. Correlations with next-router logit RMSE under nearest rounding were .104 and .349. These tiny, dependent position samples cannot validate a general sensitivity predictor.

At layer 6 static rounding slightly lowered next-router logit RMSE (.0587 to .0572), left the count of immediate top-8 changes at seven and worsened NLL by .0351. At layer 14 it increased those changes from seven to nine while improving NLL by .0296. Preserving the router's raw logits, preserving its expert set and improving token likelihood are distinct endpoints. Both static and calibrated approximations were tested on the same windows here. The 30 targets and two isolated layers make their difference exploratory.

The weight of four in the block surrogate was a design choice. The random control changes individual coordinates and does not test the specificity of fitted directions against a random-direction surrogate.

The mathematical rule chooses an adjacent code by exhaustively comparing one allowable flip per block in a cheap rank-one surrogate. It adds zero per-message bytes and 8 KiB of FP32 constants per shaped layer at each sender. On 110 real layer-6 messages, an isolated single-thread CPU run took a median 0.384 ms for the v1 nearest encoder/reconstructor versus 1.331 ms for the shaped version including adjacent-level calculation (31 interleaved measurements). The actual serialized stronger fitted codec also incurred extra temporary memory and encoder work. [Spatial microbenchmark](spatial_results/timing.json) · [Serialized codec measurements](efficiency.md)

## Reproduction

The pinned BF16 model cache from v1 and its Python environment are reused. The oracle requires gradient tracking only for the replayed suffix with frozen weights, and writes to a fresh output directory. Complete wall time after model loading was 271 seconds on the M4, including both native captures, gradient calibration and all discrete interventions.

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
PY="$HOME/Library/Caches/errorledger-env/bin/python"
"$PY" phase3/spatial_test.py
"$PY" phase3/spatial_oracle.py --out /tmp/rectification-spatial-rerun
"$PY" phase3/spatial_trust.py --out /tmp/rectification-spatial-rerun/trust.json
"$PY" phase3/spatial_bench.py \
  --directions /tmp/rectification-spatial-rerun/directions.pt \
  --out /tmp/rectification-spatial-rerun/timing.json
```
