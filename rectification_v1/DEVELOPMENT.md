# Development results

The 49 model configurations below and in the development directory were run on the same 12 WikiText-2 validation windows (1,140 scored targets). The primary selection measure was mean next-token NLL. Native BF16 scored 2.85770 and grouped BF16 2.86027.

## Feedback gain

The wire uses symmetric groups of 32 with an FP16 scale. Active residuals use FP32.

| Gain | 4-bit NLL | 2-bit NLL |
|---:|---:|---:|
| 0 | 2.88532 | 3.43392 |
| 0.25 | 2.87670 | 3.32059 |
| 0.5 | 2.89673 | 3.24826 |
| 0.75 | 2.88473 | 3.20867 |
| 1 | 2.87626 | 3.24331 |

## Symmetric group size

Four-bit gain is 1 and two-bit gain is .75. Each wire byte count includes value codes, all FP16 scales and the 16-byte header for one remote vector.

| Channels per scale | 4-bit bytes | 4-bit ordinary / rectified NLL | 2-bit bytes | 2-bit ordinary / rectified NLL |
|---:|---:|---:|---:|---:|
| 16 | 1,296 | 2.86950 / 2.87151 | 784 | 3.28383 / 3.15814 |
| 32 | 1,168 | 2.88532 / 2.87626 | 656 | 3.43392 / 3.20867 |
| 64 | 1,104 | 2.90867 / 2.88793 | 592 | 3.65497 / 3.36856 |
| 128 | 1,072 | 2.93674 / 2.89722 | 560 | 3.97099 / 3.55280 |

The .005-nat tie rule selected 32 channels over 16 at four bits because 32 used fewer bytes. The 64-channel affine alternative, at the same byte count as symmetric 32, scored 2.87961. At two bits the symmetric winner used 16 channels. Switching to four-level affine coding with 32 channels at the same budget improved NLL from 3.15814 to 2.98502. The 2-bit comparison with the original pilot therefore changes both codec and feedback configuration.

## Residual storage

The selected wire codec stays fixed in each row. The limit is the upper endpoint of the paired 95% development interval for degradation versus the FP32 arm, in nats/token. The allowed margin was .02.

| Bits | Storage | Persistent MiB | Mean NLL | Upper limit |
|---:|---|---:|---:|---:|
| 4 | fp32 | 72.00 | 2.87626 | 0.00000 |
| 4 | bf16 | 31.50 | 2.88044 | 0.01152 |
| 4 | q8 | 16.24 | 2.88304 | 0.01632 |
| 2 | fp32 | 72.00 | 2.98502 | 0.00000 |
| 2 | bf16 | 31.50 | 2.98574 | 0.01929 |
| 2 | q8 | 16.24 | 2.99794 | 0.04907 |

The sparse BF16 run produced exactly the same per-window losses as compact dense BF16 at four bits. All 8,064 eligible pairs were visited, so storing int32 keys cost an extra 32,256 bytes by the final layer. The chosen compressed four-bit ledger uses 22.56% of pilot FP32 memory. Compact BF16 at two bits uses 43.75%.

## Echo and one-bit extensions

Each Echo row uses two FP32 averages. Both gains were tested with each codec.

| Bits | Codec and group | NLL, gain .75 | NLL, gain 1 |
|---:|---|---:|---:|
| 4 | sym, 32 | 2.88006 | 2.87663 |
| 4 | affine, 64 | 2.87906 | 2.87919 |
| 2 | sym, 16 | 3.15451 | 3.18341 |
| 2 | affine, 32 | 2.98714 | 3.00300 |

One-bit sign coding with group mean magnitude scored **703.91 perplexity** without feedback and **149.91** with feedback. The message used 400 bytes. Both quality losses were large relative to native BF16 (17.42). This extension ended at development.

## Depth and placement

The prefix intervention quantizes only the indicated layers, then resumes grouped BF16. The outcome is the final model loss.

| Ranks | First low-bit layers | Ordinary NLL | Rectified NLL | Difference | Revisited remote sends, rectified trajectory |
|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 2.87737 | 2.87284 | -0.00453 | 90.89% |
| 8 | 8 | 2.87869 | 2.87038 | -0.00831 | 90.89% |
| 8 | 16 | 2.88532 | 2.88304 | -0.00228 | 90.89% |
| 32 | 16 | 2.89298 | 2.88295 | -0.01003 | 73.96% |

The final loss benefit changed with intervention depth and placement. A single monotone relationship with revisit frequency does not describe these development observations. Changing placement also changes the vectors that share a sender. Per-layer represented residual energy and correction magnitudes are available in the batch records.

[Frozen selection and hashes](results/freeze.json) · [Development measurements](results/dev) · [Selection protocol](protocol.md)
