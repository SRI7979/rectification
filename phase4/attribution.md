# Temporal retention and decoder bias

**[E] An immediate-next-layer ledger retained the fitted codec's development benefit while reducing its measured persistent storage by 27%. A stateless decoder removed nearly all the bias representable by two small lookup tables and improved direct reconstruction on every development article. Neither table matched the fitted codec with temporal feedback in live development forwards.** This is exploratory evidence on one checkpoint, eight virtual ranks and short WikiText passages. Configuration selection and confirmation are reported separately.

![Exploratory paired differences in live NLL and fixed-message reconstruction on 12 independent development articles](attribution_results/attribution.png)

[F] Each interval resamples whole articles, with the same article draw in both arms. Bars show unadjusted percentile 95% intervals from 16,000 draws. Direct reconstruction uses 24 selected positions per article. Live NLL uses 47 next-token targets per article. A zero difference is marked in panels A and C.

## Retention

[F] A residual written in layer l may be used at layer l+d if d is at most the cap. At the end of the final eligible layer we erase any missed residual. Each hit consumes a stored row and each newly quantized remote message creates a new row. A terminal residual is still present when the forward pass ends. Each independent forward starts empty. All arms use a 784-byte return packet, the fitted 2-bit codec, .75 feedback and one INT8 state value per channel with a separate FP16 scale per 64 channels. State is keyed by flattened token position and sending rank. Local groups bypass the return codec.

[E] On the existing 24-position, 16-layer fixed-message trace there were 1,823 physical return packets. The following RMS is the per-coordinate norm of the **signed sum of direct errors across senders and layers per token**. In this replay the original messages and routing remain fixed. It measures additive cancellation, distinct from propagated model error. The energy columns use squared Euclidean norms summed across events. [Fixed trace, including every layer](attribution_results/delay_trace.json)

| Max gap | Sum RMS | Reads | Eligible energy | Applied energy | Expired energy | Terminal energy | Actual table peak, bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | .05383 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | .04583 | 1,156 | 37.59 | 21.14 | 12.77 | 67.55 | 258,274 |
| 2 | .04461 | 1,506 | 42.49 | 23.90 | 3.34 | 72.41 | 332,369 |
| 4 | .04434 | 1,644 | 43.59 | 24.52 | .05 | 74.80 | 355,656 |
| Unlimited, compact table | .04434 | 1,655 | 43.62 | 24.54 | 0 | 74.82 | 355,656 |

[D] At gain .75, applied energy is .75² times the energy of the eligible history. Stored-state write energy equals eligible read energy plus explicitly expired energy plus terminal energy. The replay checks this balance numerically. Error feedback can alter the encoder's code assignment, making a later packet individually less accurate while improving the accumulated sum.

[E] Caps 1 and 2 retained 84.3% and 97.2% of the unlimited reduction in summed RMS. The final layer leaves substantial unpaid energy even with unlimited retention. The unlimited compact reference matched every read and decoded write of the original dense INT8 implementation bit for bit. The dense original needs 354,816 bytes for the same 24 positions, including its per-64 scales. The compact table's keys and stamps made it slightly larger when full.

### Live model

[E] The next table uses independent model trajectories, including the actual router at every subsequent layer. Logit RMSE uses all vocabulary entries at scored positions against native BF16. Route change is the fraction of layer–position top-eight sets that differ from native. The live sample has 12 articles, 576 input positions and 564 scored targets. [Metrics, all paired NLL intervals and energy totals](attribution_results/live_dev.json)

| Arm | NLL | PPL | Next-token acc. | Logit RMSE | Route change | ΔNLL vs fitted ordinary [95%] |
|---|---:|---:|---:|---:|---:|---|
| Native BF16 | 3.3152 | 27.53 | 41.7% | 0 | 0 | — |
| Grouped BF16 | 3.3186 | 27.62 | 41.1% | .100 | 5.6% | — |
| Fitted ordinary | 3.4996 | 33.10 | 39.4% | .926 | 45.6% | 0 |
| Cap 1 | 3.4108 | 30.29 | 40.1% | .739 | 41.2% | −.0888 [−.1306, −.0493] |
| Cap 2 | 3.4413 | 31.23 | 39.7% | .722 | 41.1% | −.0582 [−.1210, .0035] |
| Cap 4 | 3.4074 | 30.19 | 40.6% | .705 | 40.3% | −.0921 [−.1659, −.0236] |
| Unlimited CR | 3.4166 | 30.47 | 39.9% | .706 | 40.3% | −.0830 [−.1458, −.0332] |
| Compact dual EMA | 3.4144 | 30.40 | 41.7% | .744 | 41.3% | −.0851 [−.1420, −.0328] |
| Stateless rotated ordinary | 3.4295 | 30.86 | 39.9% | .851 | 44.4% | −.0701 [−.1078, −.0319] |
| Rotated CR | 3.3727 | 29.16 | 40.2% | .614 | 38.3% | −.1268 [−.1773, −.0793] |

[E] Comparing cap 1 against unlimited directly gives −.0058 nat/target [−.0579, .0578]. The interval allows both practical improvement and harm. Full-model NLL was nonmonotone across these caps, even though fixed-trace cumulative reconstruction changed smoothly. This comparison justifies testing the compact implementation and independent selection. It does not establish cap 1's noninferiority or an optimal cap.

| Live arm | Eligible sends | Applied SSE | Expired rows / SSE | Terminal SSE | Peak persistent B, incl. metadata | Key/stamp peak B | Simultaneous table B |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cap 1 | 28,613 / 44,387 | 505.55 | 13,160 / 393.69 | 1,486.06 | 6,202,810 | 14,650 | 12,437,850 |
| Cap 2 | 37,198 / 44,424 | 598.26 | 3,686 / 78.13 | 1,633.29 | 7,898,527 | 18,655 | 15,842,665 |
| Cap 4 | 40,201 / 44,448 | 621.47 | 286 / 2.83 | 1,717.27 | 8,489,170 | 20,050 | 17,029,330 |
| Unlimited dense | 40,382 / 44,414 | 620.76 | 0 / 0 | 1,705.67 | 8,515,584 | 0 | — |

[F] These are individual tensor allocation sizes for the actual 576-position forward. The compact representation stores INT32 keys and UINT8 write-layer stamps. An allocation holding expired payload is released within the layer, and the storage count includes only live row tables. The simultaneous-table diagnostic counts the old and new tables, encoded new row buffers and sorting arrays during compaction. Floating-point inputs, decoded values, quantizer workspace, observer tensors and allocator caching are separate. In particular the common last-visit observer consumes 16 bytes per padded position in every instrumented arm. These high-water measurements do not estimate whole-process RSS.

[E] A cap-1 table occupied the equivalent of 21.03 MiB per 2,048 input positions when scaling the observed density linearly, versus 28.875 MiB dense. Under worst-case routing, all seven remote ranks can write for every position even at cap 1. The write/eligible-read payload traffic for caps 1/2/4 was 154.2/172.4/178.8 MB, versus 187.6 MB dense. In addition, the generic compact table recopied surviving payload across compactions. Lower bounds on the read/write traffic for this copying were 0/110.9/150.8 MB. These are logical byte counts.

[F] Cap 1 permits a simpler implementation. Keep exactly one sorted previous-layer collection. Read and discard it before publishing the current layer's arrays. One layer stamp per table suffices and the implementation takes ownership of the newly encoded values and scales. This avoids the new-payload copies used by the general compactor. Its state bound is one layer's remote message count multiplied by 2,116 bytes per message (2,048 INT8 values, 64 scale bytes and 4 key bytes), plus a scalar layer counter.

[E] On all 22,280 examined current development returns, this specialization reproduced the general implementation's read values, expired keys and energies, and next stored values bitwise, including 14,438 hits and 6,535 expirations. Measured maximum persistent allocation on that subsampled replay was 3,131,680 bytes. An isolated 96-message single-thread update including diagnostics took median .701 ms versus .825 ms for the general cap-1 code; the measured incremental Torch tensor high-water was 2,054,752 bytes for both. With one message the medians were .084 versus .136 ms. Full-model quality and storage in the preceding tables were measured with the general compact implementation. [Specialization and measurement](attribution_next.py) · [Raw timing samples](attribution_results/next_layer.json)

## Signed-error attribution

[F] Compute error as decoded minus source in each codec's wire coordinate system. Normalize by the actual positive transmitted step or scalar codebook multiplier. Four physical 784-byte packet formats are compared. The original symmetric grid spends 4 bytes per 32-channel scale and uses three distinct signed values. Frozen affine and fitted grids each spend 4 bytes per 32 channels for scale plus zero point or intercept. Rotated ordinary uses a fixed H32 transform with one FP16 multiplier per 16 channels and a frozen four-level scalar codebook. Every packet spends 512 bytes on values and 16 on headers. Fit 16 positions per article on 48 articles. Test 24 separate positions per article on 12 separate development articles. Return groups combine the selected experts after actual BF16 gate weighting and retain the original sender and home mapping.

[E] Fitting used 59,067 full remote vectors, and fixed-message development used 22,280 vectors (45,629,440 coordinates). Signed histograms cover 712,960 coordinate samples per codec across the 16 layers, using one deterministic rotating channel per 64-wide block. The signed mean, absolute mean, RMS, signs and signed raw/scale-normalized histograms are available by all 2,048 channels, code, scale, actual lowest grid reconstruction/anchor, layer, expert, sender, number of experts in the sender group and message RMS. Expert-identified groups contain a single expert; mixed groups have a separate cell. Rotated channels index transform coordinates. [Histogram arrays](attribution_results/signed_strata.npz) · [Edges, counts and moment schema](attribution_results/bias_trace.json)

| Codec | Mean normalized error by transmitted code (0 to 3) | Energy explained by per-code mean on fit → dev, physical / normalized |
|---|---|---:|
| Symmetric | −.2781, .0005, .2783, unused | 5.08% / 24.74% |
| Frozen affine | −.1484, −.0424, .0411, .1465 | 1.95% / 8.58% |
| Fitted | −.0779, −.0435, .0426, .0783 | .78% / 3.82% |
| Rotated | .0007, −.0131, .0116, approximately 0 | .02% / .10% |

[E] For the fitted codec the raw signed means by code were −.00071, −.00038, .00036 and .00073. Mean absolute errors in scale units were .2352, .2396, .2398 and .2356. Independently fitted marginal cell means for channel, layer, sender, singleton expert, sender arity, scale, anchor and message magnitude each removed less than .02% of held physical MSE for the fitted codec. For all four codecs those individual marginals supplied very little reproducible physical squared-error reduction. Some increased held error. These are one-variable effects. Interactions, rare cases and conditional dependence across layers remain possible. [All cross-document marginal errors and coverage](attribution_results/cross_document.json)

## Intervening on fitted decoder bias

[D] Let q be the original decoded coordinate and s its transmitted step. In each layer/code cell a decoder adding s·b that minimizes training squared error uses b = Σ s(x−q) / Σ s². Freeze b in FP16. For a held-out cell, the largest reduction available to this model family on that sample would be (Σ s(x−q))² / Σ s². This retrospective projection measures the energy available to that family. Only the fitted coefficients are used to decode. A second table also conditions on the transmitted lowest reconstruction level divided by step with four fixed bins. The interventions change **decoder reconstruction only** for ordinary packets. No encoder thresholds, indices or parameter bytes change. Equivalently, the receiver uses a calibrated reproduction value for each packet-defined cell. Jointly retraining the encoder or codebook assignment is a different experiment.

[E] The table compares direct-error effects of the intervention on the same held messages to cumulative error under temporal feedback. The 95% intervals resample independent development articles and are exploratory. Every ordinary one-send SSE improvement in the first two numeric columns occurred on 12/12 articles. Both controls, reversing coefficient signs or cyclically permuting code indices, worsened all four codecs on 12/12. For fitted, changes in direct SSE were +6.11% and +3.66% respectively. [Controlled interventions](attribution_results/bias_trace.json) · [Held projections](attribution_results/bias_projection.json)

| Codec | Direct SSE removed, layer × code [95%] | With offset bin [95%] | Sum RMS ordinary | Sum RMS CR | Sum RMS corrected ordinary / corrected CR¹ | Sum RMS compact dual EMA |
|---|---:|---:|---:|---:|---:|---:|
| Symmetric | 16.14% [15.40, 16.84] | 16.14% [15.40, 16.84] | .08934 | .07320 | .08880 / .07342 | .07629 |
| Frozen affine | 4.83% [4.48, 5.16] | 13.47% [13.32, 13.61] | .05741 | .04589 | .05762 / .04621 | .04819 |
| Fitted | 2.10% [1.96, 2.22] | 7.84% [7.23, 8.40] | .05264 | .04247 | .05351 / .04325 | .04475 |
| Rotated | .60% [.44, .78] | .60% [.44, .78] | .04329 | .03358 | .04349 / .03383 | .03573 |

[F] ¹The corrected columns here use the 128-byte layer/code table. Every feedback run re-encodes the corrected current message and updates causal state from that exact decoded packet. Constant offset bins in the symmetric and rotated codecs collapse the two lookup models to one. Compact dual EMA is an adaptation of dual-history compensation with the same packet, fixed gain and INT8 storage.

[E] The layer/code table removed 99.44% of the fitted codec's held **projectable** squared error in that family. Its maximum possible direct-SSE reduction on that sample was only 2.109%. For the offset-binned table the corresponding figures were 99.44% and 7.882%. Its fitted cumulative RMS became .05021 stateless, and .04029 with CR. Even the least code-biased codec, rotated ordinary, showed a 22.4% reduction in cumulative RMS with CR. Across these four codecs more marginal code bias did not consistently give a larger relative temporal gain. The temporal benefit surviving a controlled decoder debiasing weighs against these tested bias terms explaining most of that benefit. It does not identify the remaining error as independent noise.

### Full-model decoder and cost

| Live fitted-codec arm | NLL | PPL | Logit RMSE | ΔNLL vs unlimited CR [95%] | LUT B/rank | Persistent bytes |
|---|---:|---:|---:|---|---:|---:|
| Ordinary | 3.4996 | 33.10 | .926 | .0830 [.0332, .1458] | 0 | 0 |
| Layer/code decoder | 3.5404 | 34.48 | .914 | .1238 [.0510, .1898] | 128 | 0 |
| Offset-binned decoder | 3.5201 | 33.79 | .892 | .1035 [.0190, .1931] | 512 | 0 |
| Unlimited CR | 3.4166 | 30.47 | .706 | 0 | 0 | 8,515,584 |
| Layer/code decoder + CR | 3.4278 | 30.81 | .715 | .0112 [−.0571, .0795] | 128 | 8,515,584 |
| Offset-binned decoder + CR | 3.4132 | 30.36 | .693 | −.0034 [−.0577, .0707] | 512 | 8,515,584 |
| Compact dual EMA | 3.4144 | 30.40 | .744 | −.0022 [−.0548, .0547] | 0 | 17,031,168 |

[E] The two stateless decoders reduced live logit RMSE relative to fitted ordinary but increased its point NLL. The 95% intervals for excess NLL relative to ordinary included zero in both cases. Their comparison against unlimited CR favored CR in this small screening dataset. Their different direct-SSE ranking did not predict improved language modeling. A possible additional benefit of combining the 512-byte table with CR remains unresolved.

[E] Fitting both tables for all four codecs took 14.55 elapsed seconds in the one-thread calibration. A lookup adds one table gather, one multiply and one addition per coordinate, plus groupwise bin selection for the richer table. Single-message CPU decode medians for ordinary, 128 B and 512 B were .020/.027/.034 ms. At 96 messages they were .243/.530/.685 ms. Corresponding 96-message incremental Torch allocator peaks were 3,194,880/3,981,312/5,603,328 B, with a separate Python/NumPy incremental peak of 295,857 B in all three cases. These are isolated single-thread eager implementations on the local M4, potentially contending with other development runs. Fusing gathers and reconstruction on other hardware could change the ordering and cost. No transport was timed. [Decoder benchmark](attribution_results/decoder_bench.json)

## Audit and reproduction

[F] An independent dictionary implementation reconstructed the header and each 2-bit code directly from little-endian packet bytes. Across 11 configurations × 8 synthetic layers with padded positions, it checked exact BF16 combined outputs against the live path, actual return-byte counts, eligible reads, explicit eviction and terminal state energy. The audit also independently tokenized all 84 fit, development and selection article slices, checked saved offsets and text, and found zero duplicate titles or IDs and no overlap with 122 prior WikiText validation/test titles. The original dense and compact Q8 paths agree bitwise on the historical trace. [Independent checks](attribution_audit.py) · [Audit results](attribution_results/live_audit.json)

[F] From the repository root, use the cached environment and the paired captures produced by `phase4/prediction_capture.py`. The live summary and figure additionally require the completed `dev` and `dev_extra` runs. Run the reproduction in the following new scratch directory to preserve the stored calibration, benchmark timings and freeze-bound files. The regenerated FP16 coefficients can be compared exactly; timings vary between runs.

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
PY="$HOME/Library/Caches/errorledger-env/bin/python"
PROJECT="$PWD"
REPRO=$(mktemp -d)
mkdir -p "$REPRO/phase4/attribution_results"
cp phase4/*.py "$REPRO/phase4/"
for dir in phase3 rectification_v1 olmoe; do ln -s "$PROJECT/$dir" "$REPRO/$dir"; done
ln -s "$PROJECT/phase4/results" "$REPRO/phase4/results"
cd "$REPRO"
"$PY" phase4/attribution_delay.py
"$PY" phase4/attribution_bias.py fit
"$PY" phase4/attribution_test.py
"$PY" phase4/attribution_bias.py eval
"$PY" phase4/attribution_projection.py
"$PY" phase4/attribution_strata.py
"$PY" phase4/attribution_next.py
"$PY" phase4/attribution_bench.py
"$PY" phase4/attribution_audit.py
"$PY" phase4/attribution_live_summary.py
"$PY" phase4/attribution_figure.py
```

[H] One explanation compatible with these experiments is that repaying sample-specific, directionally correlated perturbations over short causal gaps improves the hidden trajectory even when marginal code bias is small. The measured additive cancellations do not bound hidden-state propagation, discrete router changes or final language-model error. Further claims require independent quality comparisons.
