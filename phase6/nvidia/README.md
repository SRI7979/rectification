# Two physical GPUs first

[F] This package puts the frozen two-bit formats and the selected higher-rate formats through a source-bound gate on **each** real device. It then sends real variable-split records between separate ranks and compares them to the independent dense oracle before timing. The default prints a plan. It never creates a machine, installs a service or starts billing. Research packet kernels use NVRTC through CuPy and DLPack with the active Torch CUDA stream. The new kernels specialize the actual device architecture, preserve token/sender headers and return a locally decoded value to update one or two q8 histories. [CUDA implementation](device_codec.py) · [Quantizer](fit.cuh) · [Rank-space owner](owner.py) · [Historical dependencies and installation](../../phase5/dist/README.md)

[F] Use an existing Linux allocation, matching SM80+ GPUs, NVIDIA driver/toolkit, PyTorch with NCCL, CuPy for that toolkit, and the frozen Transformers/safetensors/NumPy stack. With native OLMoE validation allow >16 GB per GPU and sufficient host RAM for reference loading. The model cache contains the full BF16 checkpoint and tokenizer. The bundled short oracle fixtures suffice for packet/rank validation with no model download. The included 40 timing texts come from the Phase 4 calibration titles and cover at least the 8-rank × 4-prompt × 65-token workload on both tokenizers. [Portable work manifests](workloads.json) · [Model hashes](../../phase5/dist/checkpoint.py) · [Hardware estimate](../HARDWARE.md)

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
python -B phase6/nvidia/campaign.py --world 2 --architecture olmoe --output /fast/rect6-olmoe-packet
# On authorized hardware, --run without --checkpoint stops after the layer measurements.
python -B phase6/nvidia/campaign.py --run --world 2 --architecture olmoe --output /fast/rect6-olmoe-packet
# Use a fresh directory for a complete job on an already allocated machine.
python -B phase6/nvidia/campaign.py --run --world 2 --architecture olmoe --checkpoint /fast/olmoe-bf16 --output /fast/rect6-olmoe-live
python -B phase6/nvidia/campaign.py --run --world 2 --architecture granite --checkpoint /fast/granite-bf16 --output /fast/rect6-granite-live
```

[F] The launcher records device UUIDs, versions, peer access and topology, rejects mixed or insufficient GPUs, and writes NCCL diagnostics. If P2P is unavailable, first identify the selected transport. An explicit `--allow-fallback` labels that case. Use `--world 4` or `--world 8` on matching allocations. Physical rate comparisons require the deployment's actual split/padding and active senders. Application packet bytes, control/count traffic and observed NIC/NVLink counters are different quantities. The standalone transport control uses contiguous BF16 and preallocated return buffers under balanced and hot-rank splits. The separate two-rank FP8 gate checks variable records, peer decode, reorder and empty splits.

[F] The real layer trace phase uses archived native expert outputs and routing with rank-isolated ownership. Full checkpoints then run perturbed live expert MLPs, downstream routing, KV cache and greedy decode. Complete requests span prompt lengths 8, 32 and 64 with batches 1, 2 and 4 per rank. The harness performs same-backend checks against native and grouped transport first. Five randomized candidate blocks each include five warmups and eight timed measurements. Every stage records all-rank maximums. Full request summaries retain p50, p95, raw samples, generated ids, measured dispatch/return counts, TTFT, inter-token latency, throughput, ledger footprint and peak torch memory. Paired intervals resample timing blocks. The live engine is an eager research sharding implementation and still uses host-side expert row selection. Serving-stack latency requires a separate production comparison. [Launcher](campaign.py) · [Counters and intervals](summarize.py) · [Phase 5 metric definitions](../../phase5/dist/README.md)

[F] The overlap study uses separate CUDA streams and device events for return transport and independent home computation. The control waits for the return before starting home work. It uses identical private synthetic expert operations and precomputed splits in both schedules. It checks exact decoded output and packet parity, interleaves candidates and schedules, retains rank-max timings, and reports both the exposed join wait and full stage duration. Widths 1,024, 2,048 and 7,168 are synthetic here. Captured and live workloads above have their own explicit widths. CPU/Gloo timestamps describe host execution and scheduler progress. Only CUDA events can isolate the GPU transfer window, and physical link utilization requires link counters. [Overlap code and observables](overlap.py)

[F] Record hardware counters only where the driver permits profiling. Run Nsight Compute on individual launch shapes and Nsight Systems on a separate short collective trace. Profiling changes latency. Preserve isolated normal-run p50/p95 for performance claims. For example, with a previously passed two-device campaign at /fast/rect6-olmoe-packet:

```sh
runroot=/fast/rect6-olmoe-packet
ncu --set full -k 'regex:encode_returns|decode_returns|combine_returns' -c 12 -o "$runroot/codec-counters" python -B phase5/bench_cuda.py --candidate shared32_single --width 2048 --messages 96 --warmup 3 --reps 5 --gate "$runroot/phase5_gate.json" --output "$runroot/profiled-micro.json"
nsys profile --trace=cuda,nvtx,osrt --sample=none -o "$runroot/overlap-trace" torchrun --standalone --nproc-per-node=2 phase6/nvidia/overlap.py --backend nccl --rank-gate "$runroot/eligible_rank_gate.json" --device-gates "$runroot/device-gates" --width 2048 --messages 96 --warmup 2 --reps 5 --candidate grouped_bf16 rotated2 shared32_single --output "$runroot/profiled-overlap.json"
```

[F] Capture achieved DRAM bytes/time, achieved occupancy and SM active cycles by named kernel. Use topology-supported NVLink or NIC byte counters with an idle baseline when available. Without those counters report application-buffer throughput only. The remote decision uses matched quality and the slowest rank's full request or MoE critical path. A quicker isolated codec at a different quality cannot show a serving improvement. [Standalone production comparisons](VENDOR.md)

## Reproducing the local evidence

[F] These commands write new rank fixtures, returns and reports into user-selected scratch directories. They can execute without loading a full model or accessing the network. The four archived numerical checks run on two, four and eight **CPU processes**. Optional `--cases 2` selects the smallest scope. The separate host-translated lane kernels and LLVM compilation test a different component of the execution path. A host pass does not produce a CUDA-gate credential.

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
work=/tmp/rect6-local-reproduction
python -B phase6/nvidia/replay_local.py "$work"
python -B phase6/nvidia/gate.py --device cpu --output "$work/host-kernel-check.json"
python -B phase6/nvidia/rate_bench.py --host-check --output "$work/host-rate-check.json"
python -B phase6/nvidia/diagnosis.py --fixture "$work/2/fixture" "$work/8/fixture" --actual "$work/2/actual" "$work/8/actual" --reports "$work/2/complete.json" "$work/8/complete.json" --output "$work/diagnosis.json"
PYTHONPATH="$HOME/Library/Caches/rectification-phase5/offline-llvm" python -B phase6/nvidia/compile_offline.py --output "$work/offline.json"
```

[F] To smoke-test the CUDA stack under a smaller approved allocation, `campaign.py --run --gates-only` stops before the performance sweeps. Supplying the checkpoint also executes the untimed live numerical check. In the untimed live shadow each sender CPU-encodes the actual expert group and sender prediction with independently indexed forward-local histories. A separate count exchange and packet collective deliver those reference bytes to the home. The home constructs its token/sender map from the local routing plan, recomputes the unfused rank predictor in FP32 and combines the reference messages. A second check independently decodes the actual candidate bytes. Acceptance applies the relative-RMS threshold to each sender rank, forward and layer, and the BF16 output tolerance to every home coordinate. The two extra correctness collectives and CPU work are excluded from timings. [Two-process injected-fault regression](live_shadow_test.json) The model, executed expert shards and transported returns use the target backend. Eligibility also requires exact grouped BF16 results and the original numerical thresholds. This detects code drift on a live trajectory even where a fixed fixture passes. The subsequent timed path removes the shadow reference. [Live numerical check](live_shadow.py) · [Recurrent higher-rate kernel workloads](RATE_BENCH.md) · [Rank failure diagnosis](DIAGNOSIS.md)

[F] For small full-model CPU checks, run each architecture sequentially on a quiet host. These commands use live pretrained sharded experts on two processes with two independent eight-token engineering prompts and two greedy tokens, then archive both rank results and the local-codec shadow eligibility. The Gloo shadow exercises the plumbing and actual transport. CUDA will compare a distinct compiled device codec with the CPU oracle at the same point in a live forward.

```sh
python -B phase6/nvidia/live_local.py olmoe --checkpoint "$HOME/Library/Caches/errorledger-olmoe" --output /tmp/rect6-olmoe-live
python -B phase6/nvidia/live_local.py granite --checkpoint "$HOME/Library/Caches/rectification-granite-1b" --output /tmp/rect6-granite-live
```

The two-rank campaign also supports simultaneous BF16 or block-FP8 dispatch and return during sharded, live full-model inference. The runner validates actual routed bytes and complete model outputs against independent references before collecting latency. [Joint transport and model checks](live_joint.md)
