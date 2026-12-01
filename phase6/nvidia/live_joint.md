# Joint dispatch and return compression during sharded inference

Two Gloo processes completed live inference on seeded, randomly initialized Granite and OLMoE architectures. Both sent the real dispatch and return payloads, executed rank-private experts, and reproduced their respective numerical references exactly. Each run scored 16 next-token targets and generated two tokens per rank. These are software correctness checks. Model quality on fresh data is measured in the separate checkpoint evaluation. [Granite smoke](live_joint_tiny_granite.json) · [OLMoE smoke](live_joint_tiny_olmoe.json) · [Pretrained quality contrasts](../sideinfo/FRESH_RESULTS.md)

| Application bytes per entire request, summed over ranks | BF16 on both legs | Block FP8 on both legs |
|---|---:|---:|
| Dispatch, including expert IDs, BF16 gates and headers | 75,168 | 38,880 |
| Return, including headers | 74,304 | 38,016 |
| Off-rank count exchange | 64 | 64 |
| Total, on each of the two random fixtures | 149,536 | 76,960 |

Each fixture had 36 outbound dispatches and 36 returns. FP8 used 48.5% fewer application bytes in these fixtures. A complete benchmark on GPUs needs device-matched gates and measurements on that fabric. Three local timed repetitions exercised the reporting code under contention. [Recorded inputs and paired timings](live_joint_tiny_olmoe.json)

## Model and measurement

The runner evaluates the entire unmodified native BF16 checkpoint first, then trims the expert weights to a contiguous rank-private shard. It also materializes Granite’s packed expert slices to release the other rank’s backing storage. Routers and nonexpert parameters are replicated. Each rank owns different requests. All successive layers route their current perturbed inputs. Each arm starts with a fresh KV cache and has zero persistent codec state. [Full-model entry](live_joint.py) · [Sharded model routing and private MLP](../../phase5/dist/inference.py)

Each home rank groups the most recent top-eight BF16 gates by owner. It retains its own hidden input for local experts and sends one encoded hidden vector to every active remote rank. The owner decodes the input, runs its selected experts, multiplies by the received BF16 gates, adds the weighted contributions in FP32, casts to BF16 and sends one grouped return. The home rank accumulates its BF16 local group and decoded remote group in FP32 and casts to BF16 for the residual path. FP8 uses block-128 E4M3FN with an FP16 scale per block on both legs. The application sends a 16-byte header on both legs, eight fixed one-byte expert slots and eight fixed BF16 gate slots on dispatch, and one off-rank eight-byte count per rank per layer per forward. Unused expert/gate slot padding is counted inside dispatch. Collectives also process a local count entry. Link framing, NCCL internals and timing barriers are outside these byte counts. Physical two-rank traffic and an eight-virtual-rank simulation give different group multiplicities. [Device packet and independent scalar codebook](fp8_joint.py)

Before loading any checkpoint, the runner checks the external two-rank gate, including its source hash, rank order, backend, device, Torch version, width and numerical cells. NCCL requires matching physical GPU UUIDs, CUDA/NCCL stack, peer-access check and a recorded topology. Then the runner checks zero-split, one-way and reordered traffic on the live operator. Before timing, BF16 must match the earlier grouped BF16 implementation bit-for-bit on all prefill logits, observed prefill routes and generated IDs. FP8 must match a repeat full trajectory that packs with the independent CPU codebook and decodes with scalar exponent/mantissa arithmetic. Actual device payloads, decoded values and routing headers are also checked during the first traversal. Native BF16 is scored separately because grouping changes accumulation order. The pretrained input files are checked against the archived model hashes before loading. [External numerical gate](fp8_joint.md) · [Checkpoint verifier](../../phase5/dist/checkpoint.py)

The report includes summed next-token NLL, accuracy, perplexity, logit RMSE and maximum error, the number of token/layer top-eight sets changed and greedy token IDs. The request timings use synchronized rank maxima and include both model computation and communication. TTFT covers the full prefill and its first-token selection. ITL measures each subsequent cached step. Raw repetitions, randomized arm order, p50/p95 and a paired resampling interval over whole requests are retained. Single-host Gloo timing describes the eager CPU implementation. The small development prompts serve the numerical and systems checks. [Recorded fields and verifier](live_joint_verify.py)

## Reproduce

From the repository root, select the existing research Python environment. The example gate for Gloo has width 1,024 and 2,048. The local loop uses one Torch thread per rank and generates new output paths.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export GRANITE_THREADS=1 TOKENIZERS_PARALLELISM=false GLOO_SOCKET_IFNAME=lo0
PY="$HOME/Library/Caches/errorledger-env/bin/python"
for model in granite olmoe; do
  "$PY" -B -m torch.distributed.run --nnodes=1 --node-rank=0 \
    --master-addr=127.0.0.1 --master-port=29676 --nproc-per-node=2 \
    phase6/nvidia/live_joint.py --backend gloo --model "$model" --tiny \
    --joint-gate phase6/nvidia/fp8_joint_gloo.json \
    --warmup 1 --reps 3 --output "/tmp/live-joint-random-$model.json"
done
"$PY" -B phase6/nvidia/live_joint_verify.py \
  --joint-gate phase6/nvidia/fp8_joint_gloo.json /tmp/live-joint-random-{granite,olmoe}.json
```

For a pretrained local smoke, replace `--tiny` with `--checkpoint "$HOME/Library/Caches/rectification-granite-1b"` for Granite or `--checkpoint "$HOME/Library/Caches/errorledger-olmoe"` for OLMoE. Choose a fresh output filename. `--quality-only` runs every exact numerical check and omits timing. By default, the two ranks read different documents from the development workload. Budget enough RAM or VRAM **per rank** for the native checkpoint before sharding. [Frozen workload](workloads.json)

On an approved two-GPU machine, run the standalone gate on the same ordered devices, then the live runner. Run each command in the same environment using the same visible devices. A new writable directory is required for these output paths.

```sh
torchrun --standalone --nproc-per-node=2 phase6/nvidia/fp8_joint.py \
  --backend nccl --gates-only --width 1024 2048 --messages 1 8 --output /fast/rect6/joint-gate.json
torchrun --standalone --nproc-per-node=2 phase6/nvidia/live_joint.py \
  --backend nccl --model olmoe --checkpoint /fast/olmoe-bf16 \
  --joint-gate /fast/rect6/joint-gate.json --prompt 32 --batch-per-rank 1 --generate 4 \
  --warmup 5 --reps 12 --output /fast/rect6/live-olmoe.json
python -B phase6/nvidia/live_joint_verify.py \
  --joint-gate /fast/rect6/joint-gate.json /fast/rect6/live-olmoe.json
```

The full Phase 6 launcher includes this comparison for two-rank checkpoint runs. `--gates-only` selects untimed correctness checks in that launcher. This implementation uses eager Torch and the Phase 5 rank-private expert executor with host-side row selection. A serving-engine comparison would require a separately validated integration. [Campaign launcher](campaign.py)
