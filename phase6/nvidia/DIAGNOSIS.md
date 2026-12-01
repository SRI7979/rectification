# Two numerical failures on the isolated OLMoE CPU replay

[E] Independent replay reproduced every recorded return byte and every combined BF16 output for both orderings of both rejected arms. For each layer we reconstructed the sender-group contribution, the sender and home predictions and each compact q8 history. We reran the encoder for all eight choices of reference or distributed group, prediction and incoming history. Both arms use identical grouped BF16 expert values between implementations. The frozen output and relative-RMS gates remain in force. All coordinates and layers below use zero-based indexing. [Raw diagnosis and counterfactuals](diagnosis.json) · [Two-rank gate](full_gloo2.json) · [Eight-rank gate](full_gloo8.json)

| Original implementation | First packet change | First output gate failure | Decoded relative RMS | Output coordinates outside tolerance per pass |
|---|---|---|---:|---:|
| Two ranks, 3-bit symmetric, group 256, single ledger | Layer 2, token 11, sender 0, home 1 | Layer 2, same pair | 0.003582 | 131 |
| Eight ranks, 3-bit fitted, group 64, single ledger | Layer 0, token 2, sender 5, home 2 | Layer 1, same pair | 0.000618 | 98 |

[E] At two ranks, the layer-2 incoming histories matched exactly. Substituting the distributed FP32 sender predictor alone recreated the changed wire. In rotated group 6, the unrounded scale moved from 0.002917289501 to 0.002917289967 across the FP16 midpoint 0.002917289734. The rounded scales were 0.002916336060 and 0.002918243408. At coordinate 1708 the normalized value moved from 1.500055 to 1.499074, changing the packed code from 5 to 4. The inverse 128-wide rotation spreads that code change across output coordinates. The changed scale also affects its other rotation block. The distributed sender and home predicted identical values in this CPU replay. The ledger stored 195 different entries after this layer. Its subsequent use at layer 3 produced matching wire bytes.

[E] At eight ranks, the layer-0 group-27 least-squares slope moved from 0.0004729031934 up to the FP16 midpoint 0.0004729032516. Round-to-nearest-even selected the higher scale and the fitted intercept also changed. Every layer-0 quantization code matched, while six q8 history values changed. On the layer-1 revisit, substituting only that incoming history recreated all three differing parameter/code bytes. Substituting only the current distributed predictor reproduced the oracle’s entire layer-1 packet. At coordinate 1712, in group 26, the normalized value moved from 2.500120 to 2.498549 and the code changed from 3 to 2. The decoded relative-RMS gate passed and the combined-output ULP gate rejected the arm.

[E] Two solver interventions used only each endpoint's own dispatched BF16 data. Grouping local dispatch rows by the number of active experts and using the original per-expert FP32 matrix multiplies recovered every reference packet and placed every combined output within the unchanged tolerance for both cases and both orderings. Computing the entire predictor per message in FP64, then casting its output to FP32, passed the eight-rank replay but still failed the two-rank case. The original rank implementation's padded per-slot batched GEMMs and the frozen oracle's per-expert GEMMs represent mathematically equivalent expressions with different floating-point execution. These observations support investigating rank-local batching that follows the oracle's arithmetic. [E] A second experiment installed this count-bucket rule in independent local Gloo processes on the same 2- and 8-rank fixtures. Each process constructed the predictor from its own dispatched inputs, IDs, BF16 gates and resident parameters. All six candidate/control paths passed the original verifier in each run. Both affected candidates emitted exactly the oracle's headers, codes and parameters on both arrival orders. In the two-rank test four combined BF16 coordinates differed across both passes, each within the original ULP tolerance. Every eight-rank output coordinate matched. The test fixture has positive active gate prefixes with zero padding; the diagnostic explicitly checks that property. The unmodified candidate registrations retain their original gate decisions. The bucket arithmetic and shape sensitivity still need GPU and broader full-model validation before promotion. Its throughput was not measured.

## Reproduce

[F] With the pinned Torch 2.7.1 CPU environment, regenerate the Phase 6 portable OLMoE Gloo checks at 2 ranks / 12 positions / 4 layers and 8 ranks / 3 positions / 2 layers. Retain rank shards for the two normal and reordered passes and the complete gate reports. These commands run the corrected predictor in isolated Gloo processes and verify the new and original rank output artifacts with their recorded hashes. The regular adapter still uses its original candidate registrations.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo0
for world in 2 8
do
  if [ "$world" = 2 ]; then
    fixture=/tmp/rect6-fixture-owner
    candidate=shared32_wide_single
  else
    fixture=/tmp/rect6-fixture-8-final
    candidate=shared32_p3_single
  fi
  python -B -m torch.distributed.run --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=29726 --nproc-per-node="$world" phase6/nvidia/diagnosis.py bucket-rank --backend gloo --fixture "$fixture" --candidate grouped_bf16 shared32_plain "$candidate" --out "/tmp/rect6-bucket-$world"
done
python -B phase6/nvidia/diagnosis.py \
  --fixture /tmp/rect6-fixture-owner /tmp/rect6-fixture-8-final \
  --actual /tmp/rect6dist-frozen-2 /tmp/rect6dist-frozen-8 \
  --reports phase6/nvidia/full_gloo2.json phase6/nvidia/full_gloo8.json \
  --retested /tmp/rect6-bucket-2 /tmp/rect6-bucket-8 \
  --output /tmp/reproduced-diagnosis.json
```

## Physical diagnostic

[F] The count-bucket branch now uses device-native Torch FP32 arithmetic and the same Phase 6 adapter checks as the regular rank runner. Each endpoint buckets only its own rows. The two- and eight-process CPU runs above exercise the portable branch. Count bucketing loops over active expert counts and experts on the host, which may synchronize a CUDA stream. This implementation is a correctness diagnostic. Its default adapter registration and timing cohort remain separate. On a previously authorized CUDA allocation, substitute its completed per-device and original CUDA gate files and a matching portable rank fixture. The output directory must be fresh.

```sh
runroot=/fast/rect6-olmoe-packet
w=2
arm=shared32_wide_single
# For the other failure, use a complete 8-rank setup, w=8, and arm=shared32_p3_single.
torchrun --standalone --nproc-per-node="$w" phase6/nvidia/diagnosis.py bucket-rank --backend nccl --fixture "$runroot/fixture" --cuda-gate "$runroot/phase5_gate.json" --p6-device-gates "$runroot/device-gates" --candidate grouped_bf16 shared32_plain "$arm" --out "$runroot/bucket-rank-retest"
python -B phase6/nvidia/diagnosis.py bucket-verify --fixture "$runroot/fixture" --out "$runroot/bucket-rank-retest" --report "$runroot/bucket-rank-retest.json"
```

[F] To reproduce the exact CPU boundary cases on a second machine, prepare the 2-rank fixture with 12 portable OLMoE tokens across four layers and the 8-rank fixture with three portable tokens across two layers. A different production workload can expose other rounding boundaries. The verifier binds the alternate source hash and checks the original output and residual tolerances.
