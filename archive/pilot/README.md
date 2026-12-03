# ErrorLedger — feasibility experiment 01

From `archive/pilot/`, run `python -m pip install numpy` if needed, then `python errorledger.py --output results.csv`.

The included [results.csv](results.csv) and [run.log](run.log) were produced by the script with five seeds (0–4). Each configuration uses 64 tokens, 48 layers and 128 channels. Each token selects distinct virtual senders uniformly at random on each layer. The messages are independent Gaussian vectors scaled by sqrt(fanout). Both methods see the same original messages. Groupwise symmetric integer quantization uses groups of 32 channels, floating-point scales and signed levels from -(2^(bits-1)-1) through +(2^(bits-1)-1). The 2-bit variant uses three distinct levels. The fixed lattice experiment is not a finite-bit format. These tests do not pack integers, emulate FP8, model real expert placement, measure network traffic, or run an LLM.

The metric is root mean squared error of the accumulated reconstructed message sum versus the sum of the original messages, over token and channel dimensions. The printed summaries average five seed-level RMSEs and five ratios. The revisit fraction counts sends to a token-GPU pair seen earlier during the run, not real model routing statistics.

For full error feedback, the direct sum of communication errors is exactly the negative sum of outstanding ledger vectors, for the same sequence of source messages (up to numerical rounding). For leaky feedback, a term for discarded residuals is required. This identity does not bound the difference between an unquantized network and a quantized network that computes different subsequent messages. The included nonlinear scalar example illustrates that distinction.

For historical checksum checks, the [original pilot ZIP](../../rectification_v1/pilot-baseline.zip) preserves the filenames and directory layout recorded by the [pilot manifest](../../rectification_v1/pilot.sha256.json).

## Next gate
Use a real pretrained MoE model in PyTorch. Group the gate-weighted expert contributions per virtual sending rank before quantization; exclude local traffic from communication claims; preserve actual residual paths and subsequent router decisions. Reset ledgers between independent forwards. Verify the no-quantization path against unmodified model logits before running comparisons. Compare ordinary quantization and ErrorLedger with identical grouping, scales representation, model weights, and evaluation splits. Measure model perplexity, logit deviations, task accuracy, actual routing and overhead. Do not interpret simulated byte counts as network throughput. No claim of novelty or deployable speedup is made here.

## Pretrained OLMoE experiment

The real-model runner, routing traces, BF16 controls and matched low-bit comparisons are documented in [the OLMoE experiment](../../olmoe/README.md). See [the results and interpretation](../../olmoe/FINDINGS.md).

The synthetic script now orders the selected senders by their sampled priorities. The original `argpartition` selected the same senders on this ARM machine but returned them in a different order, which changed which Gaussian vector each sender received. With the ordering used by the saved run, all 75 rows reproduce within 3 × 10⁻¹⁵ absolute error and every printed summary matches.
