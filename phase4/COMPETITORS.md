# Competing compensation methods and ordinary codecs

[E] At 784 bytes per remote return, the strongest ordinary codec on the selection panel was rotated four-level quantization with a least-squares scale. Its NLL was 3.0953. Adding one INT8 history with CR reduced that point estimate to 3.0310. Replacing the history with BF16 nearly doubled storage and changed selection NLL by −.0006. These comparisons describe configuration selection. The frozen primary and its principal controls have a separate confirmation experiment. [Selection records](results/development.csv) · [Frozen roles](results/freeze.json)

## Compensation at matched bytes

[F] Both codecs use eight contiguous virtual ranks and 784-byte packets. CR screened gains .50/.75/1.00. The single-history Echo adaptation screened EMA decays 0/.30/.70 at gain .75. Each family had three development choices per codec. The dual-history adaptation kept decays .70/.30 and mixing weights .35/.65 fixed. Development used 12 articles with 564 targets. Selection used 24 separate articles with 1,512 targets. BF16 state variants entered after choosing structures on development. Every number in the two NLL columns is in nats per target, reported as **development / selection**. A dash indicates an unmeasured arm for that stage.

| Method | State MiB per 2,048 positions | Fitted slope/intercept, group 32 | Rotated four-level LS, group 16 |
|---|---:|---:|---:|
| Ordinary | 0 | 3.4996 / 3.1358 | 3.4295 / 3.0953 |
| Tuned CR, gain .75, INT8 | 28.875 | 3.4166 / 3.0592 | 3.3727 / 3.0310 |
| Same CR, BF16 | 56.000 | — / 3.0498 | — / 3.0303 |
| Tuned single EMA, INT8 | 28.875 | 3.4166 / 3.0592 (β=0) | 3.3584 / 3.0442 (β=.30) |
| Same single EMA, BF16 | 56.000 | — / 3.0498 (β=0) | — / 3.0448 (β=.30) |
| Compact dual EMA, INT8 | 57.750 | 3.4144 / 3.0707 | 3.3699 / 3.0367 |

[D] A single history stores β times the previous history plus (1−β) times the current quantization residual, after applying the common gain to the previously stored value. At β=0 this is exactly the CR recurrence at the same gain and precision. The repeated fitted entries above are the same model run. Both single-history methods use 14,784 bytes per padded position at INT8 with FP16 scales. A state advantage relative to a dual bank does not establish an advantage over the fair single-bank comparator. [State update](live4.py)

[E] The rotated single EMA led rotated CR by .0144 nat on development but trailed by .0132 on selection. For the fitted grid, BF16 improved the CR point estimate by .0094 on selection. Neither storage comparison establishes a population ordering. The registered tie rule first admits candidates within .005 nat of the minimum, then favors lower measured state, fewer packet bytes, less static storage and lower NLL. Across all eligible methods, the frozen primary was a **fitted-codec shared-rank-32 predictor with single EMA, β=.30**. It is identical to the selected strongest single-history comparator. The selected best compact dual used a fitted expert-mean predictor, and the best unpredicted compact dual used the rotated codec. [Promotion and tie rules](PROTOCOL.md) · [Selection code](study4.py)

## Bytes, numerical error and CPU cost

[F] Each row below uses ordinary quantization. The wire breakdown gives value / parameter / header bytes for one 2,048-channel return. Relative SSE is Σ‖decoded−input‖² / Σ‖input‖² over a fixed subsample of development sender returns from 16 layers. The separate NLL columns use actual perturbed forwards with live routing. Timings are single-thread M4 medians from 17 measurements, in **milliseconds per batch**. Each timing cell gives encoder / decoder for either 1 or 96 messages. [Raw timings, scratch, byte counts and SSE](results/cost.json) · [Full-network scores](results/development.csv)

| Ordinary codec | Wire B (total) | Relative SSE | NLL dev / selection | 1 message, ms | 96 messages, ms |
|---|---|---:|---:|---:|---:|
| Fitted slope/intercept, 2b, group 32 | 512/256/16 (784) | .04034 | 3.4996 / 3.1358 | .220 / .061 | 1.575 / .247 |
| Min/max slope/intercept, 2b, group 32 | 512/256/16 (784) | .06345 | 3.5787 / — | .042 / .022 | .740 / .229 |
| Rotated H32, least-squares FP16 scale, 2b, group 16 | 512/256/16 (784) | .03069 | 3.4295 / 3.0953 | .076 / .025 | 1.585 / .439 |
| Rotated H32, RMS FP16 scale, 2b, group 16 | 512/256/16 (784) | .18200 | 3.5111 / — | .053 / .024 | .783 / .433 |
| Rotated H32, RMS E5M2 scale, 2b, group 16 | 512/128/16 (656) | .20145 | 3.6742 / 3.2018 | .054 / .024 | .804 / .427 |
| Signed rotated H128, symmetric 3b, group 256 | 768/16/16 (800) | .03108 | 3.4693 / 3.1354 | .070 / .041 | 1.884 / 1.842 |

[E] At 96 messages, removing the fitted regression more than halved the min/max encoder time relative to fitted, while increasing relative SSE from .04034 to .06345. Switching the rotated LS scale to RMS approximately halved its encoding time and increased relative SSE from .03069 to .18200. E5M2 saved 128 bytes per packet and qualified for selection through the smaller-byte rule. Its selection NLL exceeded rotated LS by .1064. The 800-byte three-bit ordinary came within .0004 nat of fitted ordinary on selection but trailed the 784-byte rotated LS ordinary by .0400. Its registered three-bit finalist with CR achieved 3.0727 on selection. At 96 messages this implementation's dense H128 transform made decoding substantially slower. These CPU timings contain no distributed transport.

[F] Min/max and rotated RMS/FP16 missed the ordinary development promotion criterion. Consequently there is no 24-article selection estimate for either, including its CR variant. Min/max **with** CR did score 3.4101 on the 12 development articles, compared with 3.4166 for fitted CR. A separately tuned min/max feedback pipeline remains an open comparison. The source code estimates three encoder input scans for fitted and rotated LS, and two for the cheaper scaling paths. The rotated H32 reference stores 4,112 immutable bytes for the dense basis and four levels. The signed H128 implementation stores 73,728 bytes for its dense basis and sign mask. Hardware, batch size and fusion determine the deployment cost. [Roofline assumptions and GPU requirements](COST.md)
