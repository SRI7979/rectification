# ErrorLedger inside pretrained OLMoE

**ErrorLedger lowered perplexity in 11 of 12 matched comparisons and reduced full-vocabulary logit RMSE in all 12.** At 2 bits and 8 virtual GPUs, perplexity fell from 23.924 to 19.575. At 4 bits on the same placement it fell from 13.497 to 13.265, close to the native BF16 result of 13.202. At 8 bits the perplexity differences were small, and ordinary quantization narrowly won at 32 GPUs.

The experiment used 16 stratified WikiText-2 test windows of 128 tokens each, giving 2,032 next-token targets. Every method saw the same input IDs. Every layer recomputed its router on its own run's hidden states. These are sample perplexities for the January 2025 base model. [Model checkpoint](https://huggingface.co/allenai/OLMoE-1B-7B-0125/tree/9b0c1aa87e34a20052389dce1f0cf01da783f654) · [WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1) · [Exact inputs and environment](results/manifest.json)

## Quality and routing

Arrows go from ordinary quantization to ErrorLedger. Logit RMSE and changed top-eight expert sets are relative to the native BF16 model. ΔNLL is the paired difference in mean next-token loss, in nats per token. A negative difference favors ErrorLedger. The brackets give a descriptive 95% paired window-bootstrap interval.

| Virtual GPUs | Bits | Perplexity | Logit RMSE | Changed expert sets | ΔNLL [95% interval] | Windows favoring ledger |
|---:|---:|---:|---:|---:|---|---:|
| 8 | 8 | 13.251 → 13.232 | 0.112 → 0.103 | 5.7% → 5.4% | -0.0014 [-0.0044, +0.0015] | 9/16 |
| 8 | 4 | 13.497 → 13.265 | 0.336 → 0.269 | 19.0% → 17.0% | -0.0174 [-0.0272, -0.0079] | 12/16 |
| 8 | 3 | 13.964 → 13.668 | 0.663 → 0.526 | 33.7% → 30.2% | -0.0215 [-0.0470, +0.0052] | 11/16 |
| 8 | 2 | 23.924 → 19.575 | 1.414 → 1.242 | 66.9% → 64.0% | -0.2006 [-0.2655, -0.1362] | 15/16 |
| 16 | 8 | 13.239 → 13.225 | 0.109 → 0.101 | 5.5% → 5.4% | -0.0011 [-0.0043, +0.0021] | 9/16 |
| 16 | 4 | 13.520 → 13.463 | 0.341 → 0.286 | 19.6% → 17.8% | -0.0042 [-0.0150, +0.0068] | 9/16 |
| 16 | 3 | 14.261 → 13.752 | 0.663 → 0.558 | 34.3% → 32.2% | -0.0363 [-0.0578, -0.0154] | 12/16 |
| 16 | 2 | 24.048 → 20.513 | 1.428 → 1.320 | 68.2% → 65.5% | -0.1590 [-0.1963, -0.1203] | 16/16 |
| 32 | 8 | 13.234 → 13.241 | 0.107 → 0.105 | 5.5% → 5.6% | +0.0005 [-0.0024, +0.0037] | 9/16 |
| 32 | 4 | 13.435 → 13.366 | 0.343 → 0.299 | 19.8% → 18.6% | -0.0052 [-0.0200, +0.0087] | 9/16 |
| 32 | 3 | 14.400 → 13.871 | 0.671 → 0.601 | 35.0% → 33.3% | -0.0374 [-0.0649, -0.0121] | 12/16 |
| 32 | 2 | 24.435 → 23.122 | 1.444 → 1.386 | 68.6% → 67.3% | -0.0552 [-0.1092, +0.0041] | 12/16 |

Five of the twelve intervals lie entirely below zero. All three 8-bit intervals span zero. The strongest result was the 2-bit, 8-GPU placement, where 15 of 16 windows improved. At 32 GPUs the 2-bit improvement was smaller and its interval spanned zero. The same 16 windows contribute to every comparison, and the intervals are unadjusted for multiple comparisons. The study supports a low-bit quality benefit on this sample. Generalization to longer contexts, other corpora and other expert placements remains open. [Window losses](results/windows.csv) · [Paired results](results/paired.csv)

![Paired loss differences for each bit width and placement](results/paired_nll.png)

## What changed inside the model

Each forward recorded 262,144 expert selections and their gate weights across 16 layers and 2,048 input positions. All first-layer routes matched the reference. The 4-bit, 8-GPU ordinary and ledger runs both changed 19.0% of expert sets in layer 1, immediately after the first perturbation (layers are numbered from zero). By layer 15 the corresponding figures were 22.8% and 19.2%. The ledgers affected later computation even though both methods began with identical inputs and zero accumulated residual. [Per-layer routing traces](results/traces)

| Control | Perplexity | Logit RMSE vs native | Changed expert sets |
|---|---:|---:|---:|
| Native BF16 | 13.2019 | 0 | 0% |
| Quantization disabled, upstream summation order | 13.2019 | 0 | 0% |
| Grouped BF16, 8 GPUs | 13.2012 | 0.0974 | 5.07% |
| Grouped BF16, 16 GPUs | 13.2330 | 0.0959 | 5.03% |
| Grouped BF16, 32 GPUs | 13.2109 | 0.0982 | 5.18% |

The instrumented upstream-order control matched every native logit and expert ID bit-for-bit. Sender grouping changes the order of BF16 rounding, and near a routing boundary that can change which expert is selected. All 48 same-input grouped layer checks passed. The largest observed channel error used 53.6% of its local rounding tolerance. Grouping alone therefore accounts for a measurable part of the 8-bit logit deviations. At 2 bits even the best ledger run remained more than six perplexity points above native BF16. Cancellation of direct message errors supplies no bound on the end-to-end prediction error of a network that computes new messages from perturbed inputs. [Layerwise checks](results/grouped_parity.csv) · [Control and repeat verification](results/verification.json)

## Ledger cost and return traffic

The revisit fraction below comes from projecting the native trace onto each placement. It counts a remote return to a token–sender pair that already communicated in an earlier layer. Ledger memory is the actual dense FP32 residual tensor for the full batch. Logical reads and writes count one residual vector read and one write per remote send. The host timer isolates ledger allocation and residual reads, addition, subtraction and writes. Ranges cover the four bit widths.

| Virtual GPUs | Native remote returns | Revisits | Ledger memory | Logical ledger reads + writes per forward | Timed ledger work |
|---:|---:|---:|---:|---:|---:|
| 8 | 157,849 | 90.9% | 128 MiB | 2.58–2.59 GB | 0.32–0.39 s |
| 16 | 209,456 | 85.3% | 256 MiB | 3.43 GB | 0.55–0.68 s |
| 32 | 240,688 | 74.0% | 512 MiB | 3.94 GB | 0.68–0.73 s |

The 2-bit perplexity benefit declined as pairs revisited less often. Changing placement also changes which expert vectors are summed before quantization, so both factors vary together. Ordinary forwards took 61.2–66.5 s and ledger forwards 61.4–66.0 s on the local CPU, including model execution and emulation. These timings come from one measured forward per grid point.

| Remote return format | Bytes per 2,048-channel vector | Theoretical savings vs grouped BF16 |
|---|---:|---:|
| BF16 | 4,096 | 0% |
| 8-bit integer + FP32 scales | 2,304 | 43.75% |
| 4-bit integer + FP32 scales | 1,280 | 68.75% |
| 3-bit integer + FP32 scales | 1,024 | 75.00% |
| 2-bit integer + FP32 scales | 768 | 81.25% |

Ordinary quantization and ErrorLedger use the same message format. In the 4-bit, 8-GPU pair, both produced 157,787 remote returns and the same theoretical 201,967,360 return bytes. BF16 for that message count would take 646,295,552 bytes. In other pairs, routing changes can change the message count. The accounting excludes local groups, dispatch traffic and transport overhead. All execution was on one Mac, with no network performance measurement. [Per-run quality, timing and byte counts](results/metrics.csv)

## Reproduction

The source archive matched the four starter experiment files. Before editing the repository, the synthetic self-tests passed and an isolated rerun with the saved sender ordering reproduced all 75 reference rows within 3 × 10⁻¹⁵ absolute error. The script now makes that ordering explicit for ARM and x86. The saved starter CSV and log are preserved.

The full OLMoE experiment ran on a 16 GiB Apple M4 CPU using four PyTorch threads and disk-backed BF16 weights. A pretrained-layer Metal test passed. Full-model Metal compilation caused memory pressure, so the full sweep used the CPU. No cloud compute was provisioned and no money was spent. All six downloaded FP32 source shards passed the publisher's hashes before BF16 conversion. A fresh 2-bit, 32-GPU ledger forward reproduced its logits, expert IDs and gates bit-for-bit. The recorded traces were independently recounted to verify remote returns, revisits and byte estimates for all 27 grouped runs. [Reproduction commands and implementation details](README.md)
