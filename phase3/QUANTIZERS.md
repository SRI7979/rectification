# Quantizer and rotation ablations

At the frozen two-bit packet budget of 784 bytes, a fixed Hadamard transform and calibrated scalar levels reduced relative squared error from 0.16564 for ordinary v1 affine to 0.09102 on the diagnostic trace. This combines three changes to the ordinary codec, including a smaller group enabled by eliminating the transmitted offset. The clean rotation ablation on the same affine format gave a smaller distortion reduction and a *worse* live-model loss. [Complete trace trials](results/trace_screen.json) · [Small full-model development records](results/screen)

## Paired fixed messages

We fitted on 877 remote vectors from the first 48-token WikiText validation prefix and scored every candidate on the same 946 vectors from the second prefix. Each prefix contributed twelve recorded positions across all 16 layers under eight contiguous virtual ranks. The stride-four capture represented only two of the eight possible home-rank residues. The activations came from a grouped-BF16 trajectory. The endpoint is the sum of squared original-coordinate reconstruction errors divided by the sum of squared source values. The final layer accounts for 53.98% of source energy in the diagnostic prefix, and the last four layers account for 90.16%. This weighting matters because layers differ in scale and downstream sensitivity. These two short prefixes cannot support corpus-level uncertainty estimates. [Trace provenance](temporal_results/trace.pt) · [Calibration and assignment code](calibrate.py)

**Matched rotation.** The transforms are normalized Walsh–Hadamard matrices. A signed transform applies a deterministic vector of ±1 before rotating. The decoder uses the transposed transform and signs in reverse order. Reconstruction and stored temporal residuals use original model coordinates. A preinstalled transform and seed add zero per-message bytes. Each row below holds the quantizer, group width, numeric parameter precision and byte budget fixed across transforms. Calibrated scalar codebooks are fitted separately to the distribution under each basis. The affine row needs no fitted codebook and isolates the rotation itself.

| Bits | Codec and group | Bytes | Identity | Fixed H32 | Signed H32 | Signed H128 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | v1 affine, 32 | 784 | 0.16564 | 0.14553 | 0.14546 | 0.15327 |
| 2 | Symmetric Lloyd, 16, refit | 784 | 0.17133 | 0.09102 | 0.09132 | 0.09346 |
| 2 | Symmetric Lloyd, 32, refit | 656 | 0.20705 | 0.09940 | 0.09966 | 0.10195 |
| 2 | Symmetric Lloyd, 64, refit | 592 | 0.23001 | 0.10451 | 0.10491 | 0.10649 |
| 3 | Symmetric Lloyd, 32, refit | 912 | 0.06353 | 0.02916 | 0.02917 | 0.02880 |
| 3 | Symmetric Lloyd, 64, refit | 848 | 0.09044 | 0.03090 | 0.03107 | 0.03081 |
| 4 | Symmetric Lloyd, 32, refit | 1,168 | 0.01453 | 0.00766 | 0.00763 | 0.00774 |
| 4 | Symmetric Lloyd, 64, refit | 1,104 | 0.02711 | 0.00849 | 0.00848 | 0.00854 |

The two-bit fixed-H32, group-16 configuration uses four FP32 shared levels approximately ±0.45053 and ±1.46799, one FP16 scale per 16 channels, and two packed index bits per channel. Its static reconstruction table requires 16 bytes per installed table. Relative to identity with the same calibrated design, rotation almost halved distortion. At group 32, fixed and signed H32 scored within 0.0003 of each other for the four-level refit. H128 gave the lowest measured three-bit distortion at both group widths. The fixed unsigned H128 variant was outside this screen, so the H32/H128 comparison also changes sign handling when contrasted against fixed H32. [Shared levels and calibration](results/calibrated.json)

The current CPU simulator caches each dense FP32 transform matrix. H32 uses 4,096 static bytes and H128 uses 65,536. Signed transforms also cache 8,192 bytes for the 2,048 FP32 signs. These constants can be generated locally from a shared manifest. A production fast Hadamard implementation could change those storage and compute costs. The simulator's actual encode/decode timings and working-memory measurements are recorded separately. [Efficiency measurements](efficiency.md)

A secondary fixed-trace check gives all 16 layers equal weight, then separately examines the sum of remote errors for each token and layer before the final BF16 cast. Signed H32 improved affine relative SSE in 15 of 16 layers and reduced the equally weighted error from 0.16755 to 0.15871. Summed error energy divided by the common total sender energy also fell, from 0.17249 to 0.14725. Thus final-layer dominance and immediate cross-sender cancellation alone did not explain the adverse affine loss result on the four live development prefixes. For the group-16 Lloyd refit, identity-basis sender SSE was 0.17133, but summing errors raised its energy ratio to 0.29306, indicating appreciable positive cross terms. Fixed H32 lowered these two figures to 0.09102 and 0.09726. This observation suggests sender-error alignment may matter for this codec. It cannot establish causation on a different, live trajectory. [Supplementary fixed-message checks](quantizer_tables.py)

**Scale fitting.** The initial scalar code is chosen from a normalized group RMS. One least-squares refit computes the scale minimizing squared error conditional on those initial codes. After rounding the scale to its transmitted precision, the encoder reassigns the codes once. This local update has no globally optimal discrete-code guarantee. At two bits with fixed H32, group 32, RMS gave 0.11330 and refitting gave 0.09940. The corresponding group-16 pair was 0.10802 and 0.09102. Three-bit signed H128, group 32 improved from 0.03112 to 0.02880. Four-bit signed H32, group 32 improved from 0.00855 to 0.00763. At three and four bits, identity-basis signed-uniform codecs gave 0.06790 and 0.01612 with the same group and byte cost as the respective group-32 Lloyd rows.

A supplementary calibration compared fixed RMS multipliers 0.75, 0.85, 0.90, 0.95, 1.00, 1.05 and 1.10 for the two-bit fixed-H32, group-32 codebook. The first prefix favored 0.85. On the other prefix it scored 0.11119, compared with 0.11330 for unit scale, 0.10977 for the predefined 0.90 probe and 0.09940 for a per-group refit. This global clipping fit had limited transfer and ended at trace screening. Removing the symmetry constraint on the four reconstruction levels at unit RMS changed 0.11330 to 0.11331 under fixed H32 and 0.11362 to 0.11348 under signed H32. The asymmetric codebook provided little gain in this test. [Supplementary trace measurement](quantizer_tables.py)

## Numeric parameters and total bytes

Every scalar trial serialized the little-endian packet and decoded from it, including the reduced-precision parameters. These rows use the same two-bit, group-32 input vectors and fixed H32 transform. RMS fits are unrefitted here to isolate parameter precision. Values cost 512 packed bytes per 2,048 channels. Every packet adds a 16-byte header.

| Codec | Transmitted numeric parameters | Parameter bytes | Total bytes | Relative SSE |
|---|---|---:|---:|---:|
| Affine | FP16 scale and FP16 zero point per group | 256 | 784 | 0.14553 |
| Affine | FP16 scale and UINT8 zero point per group | 192 | 720 | 0.14553 |
| Lloyd | FP16 group scales | 128 | 656 | 0.11330 |
| Lloyd | FP8 E5M2 group scales | 64 | 592 | 0.11392 |
| Lloyd | Power-of-two group scales, 1 byte each | 64 | 592 | 0.12127 |
| Lloyd | FP16 peak plus 64 UINT8 relative scales | 66 | 594 | 0.11331 |

The group-32 affine packet therefore uses 3.0625 effective bits per channel after charging offsets, scales and the header. The 656-byte and 592-byte Lloyd examples use 2.5625 and 2.3125 effective bits. Grouped BF16 uses 4,112 bytes, including the same header. Per-message ratios are format properties. Actual bytes per target additionally depend on routing.

The unsigned affine zero point rounds and clips to [0,255]. Its actual fixed-H32 distortion was 0.145532 against 0.145533 with FP16. One-sided groups can lose their minimum anchor with this replacement, so this trace agreement does not imply identical outputs. Hierarchical scaling cut the scalar parameter burden almost in half with minimal measured distortion. At a comparable total budget, group-64 FP16 scales with fixed H32 and refitting produced 0.10451 in 592 bytes. Computational cost of the refit and its quality under live routing are separate comparisons. The small screen promoted the two best available two-bit scalar frontier points by its prespecified rule, 784 and 656 bytes. Some parameter savings could still be useful under a tighter cap. [Physical packet format](codec.py) · [Prespecified promotion rule](PROTOCOL.md)

**Small vector codebook.** A calibrated 2-D codebook uses one 4-bit index for two adjacent rotated channels. It compared 16 two-component centroids per pair, with signed H128 and FP16 group-32 scales. Its estimated packet requires 512 code bytes, 128 scale bytes and a 16-byte header, plus a 128-byte static FP32 table at each participant. The prototype quantized the scales and assigned real indices. The 656-byte VQ wire size follows from the specified packing and was not serialized end to end in this trace-only branch. It scored **0.10000**, improving on the scalar refit in the *same* H128 basis (0.10195) but slightly behind the best 656-byte scalar codec (0.09940, fixed H32). Its assignment searched all centroids and took 0.043 seconds for 946 vectors. That timer excludes rotation and scale computation and is incommensurate with a full-packet timer. The search added little under the same byte budget, so VQ stopped at development. [Implementation and learned centroids](results/trace_screen.json)

The best scalar trace distortions at two bits were 0.10451 in 592 bytes, 0.09940 in 656 bytes and 0.09102 in 784 bytes. Three-bit bests were 0.03081 in 848 bytes and 0.02880 in 912 bytes. Four-bit bests were 0.00848 in 1,104 bytes and 0.00763 in 1,168 bytes. These are minima among screened methods at those exact packet sizes, on the same diagnostic prefix that informed promotion. Rotation and scalar quantizer fitting are established codec techniques. Improvements in these ordinary arms cannot be credited to Causal Rectification. [Prior-work analysis](PRIOR_WORK.md)

## Full-model development ablations

The four small-screen windows each contributed 63 next-token targets, for 252 in total. Every arm used the pretrained model with its own perturbed routing. The screen served configuration selection. A return packet of the same size can incur different total traffic because live routes produce different numbers of remote groups. The Echo rows are adaptations to sparse expert returns. Native BF16 scored 3.07057 nats/target, and grouped BF16 scored 3.07354.

| Bits | Codec | Group | Transform | Ordinary NLL | CR NLL | Echo NLL | CR − ordinary NLL [95%] | Return KiB/target, ordinary / CR |
|---:|---|---:|---|---:|---:|---:|---|---|
| 2 | affine | 32 | Identity | 3.35905 | 3.16587 | 3.20002 | -0.19318 [-0.25304, -0.10154] | 59.93 / 59.94 |
| 2 | affine | 32 | Signed H32 | 3.49070 | 3.31829 | 3.31029 | -0.17242 [-0.30387, -0.07583] | 59.86 / 59.80 |
| 2 | Lloyd | 16 | Fixed H32 | 3.30858 | 3.20869 | 3.18460 | -0.09990 [-0.18761, -0.01219] | 59.90 / 59.90 |
| 2 | Lloyd | 16 | Identity | 5.40812 | 3.39835 | — | -2.00978 [-2.16185, -1.77189] | 59.46 / 59.99 |
| 2 | Lloyd | 32 | Fixed H32 | 3.25247 | 3.15074 | — | -0.10173 [-0.12368, -0.07540] | 50.18 / 50.08 |
| 3 | Lloyd | 32 | Identity | 4.23192 | 3.43842 | — | -0.79350 [-0.89627, -0.60476] | 69.20 / 69.60 |
| 3 | Lloyd | 32 | Signed H128 | 3.20049 | 3.17415 | 3.19434 | -0.02634 [-0.08860, +0.03592] | 69.77 / 69.71 |
| 3 | Lloyd | 64 | Signed H128 | 3.21098 | 3.14473 | — | -0.06624 [-0.10222, -0.03027] | 64.65 / 64.77 |
| 4 | Lloyd | 32 | Identity | 3.43430 | — | — | — | 89.04 / — |
| 4 | Lloyd | 32 | Signed H32 | 3.05435 | 3.05829 | — | +0.00393 [-0.03172, +0.05403] | 89.35 / 89.30 |
| 4 | signed-uniform | 32 | Identity | 3.08315 | 3.09224 | — | +0.00909 [-0.03476, +0.05294] | 89.24 / 89.16 |

The table uses exact empirical paired-window bootstrap intervals over all 4⁴ resamples. Each draw recomputes summed next-token NLL divided by the number of targets. These are exploratory 95% intervals unadjusted for multiple comparisons. For the frozen affine packet, CR uses its BF16 ledger and Echo uses its two FP32 histories. The calibrated codec arms use INT8 residuals or two INT8 Echo histories. Gain is .75, except for the frozen four-bit signed-uniform CR control at gain 1.

For the frozen two-bit affine codec, adding signed H32 **increased** NLL by +0.13165 [+0.02858, +0.20823] for ordinary, +0.15242 [−0.00244, +0.30728] for CR and +0.11027 [+0.01795, +0.19691] for Echo. Both bases still benefited from temporal feedback on this screen. The matched CR-minus-ordinary difference changed from −0.19318 to −0.17242. There was no clear advantage over full Echo in either basis. CR minus Echo was −0.03415 [−0.14783, +0.07953] in the identity basis and +0.00800 [−0.08171, +0.06982] with rotation.

For calibrated group-16, two-bit levels, fixed H32 strongly improved the ordinary model (5.40812 to 3.30858). The additional benefit available from CR shrank from −2.00978 in the poor identity codec to −0.09990 for rotated packets. The 656-byte group-32 alternative gave lower NLL than the 784-byte group-16 alternative in both ordinary and CR runs, despite worse trace distortion. Compact Echo beat CR by 0.02408 at two bits in the group-16 comparison. At three bits, CR beat compact Echo by 0.02019 in the group-32 comparison. These directions differ and were observed during configuration selection. The four-bit signed H32 ordinary codec marginally outscored CR. Its NLL estimate below native BF16 on four windows is insufficient evidence of better quality than native.

These results make the ordinary-quantizer control consequential. The original best trace score selected a different group width than the best live two-bit loss. The clip fit, unsigned zero point, hierarchical scales and 2-D VQ have trace measurements only. Frozen confirmation addresses generalization of the promoted arms. [Screen plan with exact input tokens](results/screen_plan.json) · [Per-item raw scores and return-byte counts](results/screen)

## Additional ordinary baselines

The first small screen showed that lower trace distortion could predict the wrong LM-loss direction for the zero-aware affine quantizer. Before expanded development, an adaptive challenge added a uniform scalar codec with a per-group fitted intercept and positive slope. It starts from min/max code assignments, fits a least-squares slope, rounds the slope to FP16, fits the centered intercept with that rounded slope, rounds the intercept to FP16, and reassigns the integer indices. This sends the same number of bytes as a two-parameter affine packet at the same group width. The challenge uses groups of 32 at two bits and 64 at three bits, giving 784 and 912 bytes, respectively. Both fit parameters are computed entirely at the sender.

The first trace prefix selected signed H32 at two bits and signed H128 at three. The two-bit first-prefix identity and selected-rotation relative SSEs were 0.11259 and 0.08983. The three-bit figures were 0.04839 and 0.02882. Scoring the resulting configurations on the second trace prefix gave 0.12322 and 0.09951 at two bits, 0.05126 and 0.03062 at three. On that same second prefix the ordinary three-bit identity controls scored 0.06790 (signed-uniform, group 32) and 0.05440 (zero-aware affine, group 64). No challenge configuration uses this second-prefix reanalysis for rotation selection. [Challenge registration](PROTOCOL.md) · [Basis selection on the first prefix](results/offset_trace.json) · [Uniform fit](offset.py)

| Bits | Codec | Group | Transform | Ordinary NLL | CR NLL | Echo NLL | CR − ordinary NLL [95%] | Return KiB/target, ordinary / CR |
|---:|---|---:|---|---:|---:|---:|---|---|
| 2 | fitted slope + intercept | 32 | Identity | 3.23678 | 3.11994 | — | -0.11685 [-0.22301, -0.01068] | 59.86 / 59.83 |
| 2 | fitted slope + intercept | 32 | Signed H32 | 3.26288 | 3.12069 | — | -0.14219 [-0.28895, -0.03116] | 59.96 / 59.83 |
| 3 | affine | 64 | Identity | 3.16771 | 3.14422 | — | -0.02349 [-0.06076, +0.01938] | 69.64 / 69.66 |
| 3 | fitted slope + intercept | 64 | Identity | 3.17416 | 3.13533 | — | -0.03883 [-0.06592, -0.01174] | 69.71 / 69.77 |
| 3 | fitted slope + intercept | 64 | Signed H128 | 3.11194 | 3.12246 | — | +0.01053 [-0.03358, +0.07005] | 69.79 / 69.66 |
| 3 | signed-uniform | 32 | Identity | 3.12882 | 3.13289 | — | +0.00407 [-0.08662, +0.09476] | 69.75 / 69.70 |

The unrotated two-bit challenger produced 3.23678 nats/target as ordinary quantization and 3.11994 with INT8 CR. Under the same packet budget the original v1 affine pair scored 3.35905 and 3.16587. The 656-byte Lloyd/32 pair scored 3.25247 and 3.15074 while using about 16% fewer return bytes. Choosing between these families requires the quality–communication curve. At three bits, signed H128 with fitted slope and intercept produced the strongest ordinary small-screen NLL of 3.11194 in 912 bytes. Adding CR gave 3.12246, a difference of +0.01053 with a wide paired interval. The unrotated three-bit fit did benefit from CR on this sample, despite higher absolute NLL. A strong ordinary comparison can therefore change whether temporal state is worth maintaining. These are development outcomes on the same four windows that motivated the challenge. Expanded development selected configurations, and only the frozen comparisons on fresh data can support confirmatory conclusions. [Challenge plan](results/challenge_plan.json) · [All 13 challenge forwards](results/challenge)


## Reproducing the tables

From the repository root, use the pinned pilot environment after running the Phase 3 development stages. These commands read the saved packets’ source activations and per-window measurements. They perform no pretrained-model forwards.

```sh
export PYTHONDONTWRITEBYTECODE=1
PY="$HOME/Library/Caches/errorledger-env/bin/python"
"$PY" phase3/quantizer_tables.py trace
"$PY" phase3/quantizer_tables.py screen
"$PY" phase3/quantizer_tables.py challenge
```

