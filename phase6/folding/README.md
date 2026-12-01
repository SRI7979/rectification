# Can predictor arithmetic share an expert GEMM?

[E] On a recorded OLMoE development layer, appending the input projection preserved every pretrained expert result and changed every measured predictor input latent. Subtracting an expanded prediction inside the down projection changed all 928 remote return packets. The exact-resident and rank-space implementations therefore retain the pretrained expert arithmetic and its BF16 boundaries. [Operator and timing experiment](test_fold.py) · [Numerical observations](cpu.json)

## What can be combined

[D] Using row vectors, for sender s the frozen prediction is

    z = h V
    latent_s = sum over e on s of g_e (z C_e)
    bias_s   = sum over e on s of g_e b_e
    p_s      = bias_s + latent_s U

[F] The expert computes a nonlinear intermediate a_e = SiLU(h W_gateᵀ) ⊙ (h W_upᵀ), then a down projection. The original Phase 5 implementation already reused z, aggregated gate-weighted rank-32 factors per sender, and fused final prediction arithmetic into packing/combination in its Metal path. New Phase 6 work keeps these data on the MPS stream, uses batched projections and tests a single owner-side U expansion across remote messages. The owner reads each packet’s prediction coefficient (zero, half or one), weights both its bias and latent accordingly, and keeps the uncompressed local contribution separate. Sender feedback still operates on the individual transmitted innovation. [Frozen implementation](../../phase5/results/PREDICTOR_COST.md) · [Owner reduction](../resident/device.metal)

[D] Appending Vᵀ below the native gate/up weights can produce z in the same kernel. Only the native gate and up outputs feed the nonlinearity. A BF16 output epilogue rounds the appended result to BF16, whereas the frozen predictor multiplies BF16 inputs and parameters in FP32 and retains FP32 z. A custom mixed-output epilogue could preserve the two output types. If folded separately into each active expert, it repeats d×r MACs for each additional expert on a sender receiving the same token. Physically appending BF16 V to all 64 OLMoE experts adds 8 MiB per layer at d=2,048 and r=32, compared with a 128 KiB shared copy. A grouped/tiled kernel could reference one copy while still repeating arithmetic and loads.

[D] In exact arithmetic, concatenating [a_e, z C_e] with the stacked down and negative-U matrices computes a_e W_downᵀ − (z C_e) U. Gate weights and the intercept must be applied at the proper stage. The deployed reference first rounds the native expert output, multiplies its gate at the model’s precision, groups the gated contributions and rounds the group before subtracting its prediction. Neither distribution of the subtraction across experts nor FP32 promotion implements those intermediate roundings. A custom grouped epilogue that retains each native round and waits until the last expert on the sender can fuse some memory traffic. Its dependencies still include group completion, scale fitting and pack/feedback. Rank 32 adds 32 columns to an intermediate width of 1,024. A tile-aligned dimension alone gives no occupancy or memory-bandwidth guarantee.

## Which effects were measured

[E] We loaded the pretrained gate/up/down weights, calibrated V, C, U, b, gates and 192 actual hidden rows at layer index 5. Re-executing every selected expert reproduced all 3,145,728 archived BF16 elements. Enlarging the BF16 gate/up matrix kept those elements equal on CPU. Its 49,152 appended latent values differed from the FP32 reference, with 0.001658 relative RMS. The joint down product agreed with its unrounded FP64 identity to 3.68×10⁻¹⁸ maximum relative RMS across experts. After native grouping boundaries, its residual relative RMS discrepancy was 0.002874. Of 727,552 serialized bytes, 90,334 differed. These checks use CPU arithmetic. [Reference tensors and errors](cpu.json)

[E] One expert, warm resident weights, M4 synchronized host medians in microseconds. Five warmups precede 21 interleaved repetitions. The standalone timings omit routing, group completion and transport. The separate-down control materializes the two outputs, while the joint operation concatenates inputs and produces a residual. These operations implement different rounding schedules.

| Expert rows | Gate/up + separate FP32 z | Gate/up + appended BF16 z | BF16 down + separate expansion | Joint FP32 down |
|---:|---:|---:|---:|---:|
| 1 | 525.7 | 425.0 | 468.2 | 543.3 |
| 32 | 480.4 | 389.8 | 342.3 | 400.5 |
| 256 | 3,377.8 | 3,235.1 | 1,839.4 | 2,092.1 |

[E] The merged down product was slower at all three tested shapes. We stopped its optimization at the packet test. The measured input product saved some time per expert, but duplicates work across expert partners and introduces a predictor approximation. The independent mixed-precision study tests the quality sensitivity of endpoint arithmetic. [Raw M4 samples and p95](mps.json) · [Full model precision interventions](../sideinfo/README.md)

From repository root in the original environment:

```sh
export PYTHONDONTWRITEBYTECODE=1
python -B phase6/folding/test_fold.py --device cpu
python -B phase6/folding/test_fold.py --device mps
```
