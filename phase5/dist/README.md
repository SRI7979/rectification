# Independent endpoints, transport and live inference

[E] Gloo exchanged actual application buffers between separate CPU processes on the M4. A third process compared archived return records and home outputs with the frozen Phase 4 implementation. Two forward passes per candidate changed dispatch and return order and reset every sender's ledger. BF16 grouping and direct FP32 transport reproduced the grouped oracle exactly. Zero feedback reproduced stateless predictive packets exactly. All 4,004 returned records across ten candidates and three controls had the expected header and routing identity. Every tested compressed code byte matched. In the eight-process OLMoE stress case, four FP16 parameter bytes differed across the two passes for exploratory shared32 with original CR. The relative RMS discrepancy of decoded signals was 0.00000372. Every check passed the numerical criteria in `verify.py`.

| Model / processes | Positions × layers | Remote returns per pass | Grouped BF16 return B | Shared32 return B | Dispatch B incl. padding | Padding B | Counts B |
|---|---:|---:|---:|---:|---:|---:|---:|
| OLMoE / 2 | 12 × 4 | 48 | 197,376 | 37,632 | 198,528 | 543 | 64 |
| OLMoE / 4 | 3 × 3 | 26 | 106,912 | 20,384 | 107,536 | 456 | 288 |
| OLMoE / 8 | 2 × 2 | 20 | 82,240 | 15,680 | 82,720 | 387 | 896 |
| Granite / 2 | 10 × 6 | 60 | 123,840 | 24,000 | 125,280 | 678 | 96 |

[E] The eight-rank run included six empty homes and zero outgoing returns on three expert ranks in the first layer. The maximum absolute sender/home prediction difference was 0.00003433 on the four-rank run. The offline check bounds output differences by one local BF16 spacing plus an FP32 roundoff allowance. It also requires relative decoded RMSE at most 0.001, exact metadata fields, exact reordered/reset records and exact zero-gain controls. Results provide the actual element mismatch counts and maximum errors, including the full-precision predictive residual control. Histories use one compact sender-local row per possible remote token, with local tokens omitted. See [case reports](results).

[F] A token's home sends the BF16 hidden vector, IDs and BF16 weights for the experts owned by one destination. Dispatch uses a fixed row pitch of `16+24+2H` bytes. Up to seven unused expert slots produce explicit zero padding after the logical `16+3k+2H` record. The sender multiplies native expert returns by BF16 gates and sums by sender in FP32, then rounds to BF16. Both endpoints build their own predictions from available information and pinned shared weights. Returns have a 16-byte header with token, sender, home and format, followed by actual packed codes and parameters. The receiver associates returns by their headers and adds local and decoded remote contributions in sender order. Each layer exchanges int64 counts once, costing `8P(P−1)` aggregate off-rank user bytes. The protocol exchanges variable row counts without cross-rank return padding. Data-plane counts include one copy per sender. Gloo/TCP, NCCL, link framing, retransmissions and topology can add traffic beyond these buffers. The additional FP32 prediction audit exchange exists only in correctness mode.

[F] Portable archives contain small, real, **development** captures for both widths. Fixture preparation builds disjoint home inputs, rank-private expert returns and separate golden answers. The distributed workers load only their own input shard and shared predictor parameters. The offline verifier alone reads the oracle. The prepared trace fixes the hidden states and routing per layer. The live inference program instead recomputes each router from perturbed hidden states and actually runs local expert MLPs.

## Reproduce the CPU checks

From the repository root, activate the original research environment or a Python 3.12 environment with Torch 2.7.1, Transformers 4.48.1, PyArrow 20.0.0, safetensors 0.5.3 and NumPy. Keep previous experiment folders read-only. Create each fixture in a fresh external directory.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export CACHE="$HOME/.cache/rectification-phase5" BACKEND=gloo
mkdir -p "$CACHE"
# macOS loopback only
export GLOO_SOCKET_IFNAME=lo0
python phase5/dist/prepare.py --architecture olmoe --world 2 --tokens 12 --layers 4 --source portable --out "$CACHE/olmoe2"
N=2 FIXTURE=olmoe2 phase5/dist/run_checks.sh
python phase5/dist/prepare.py --architecture granite --world 2 --tokens 10 --layers 6 --source portable --out "$CACHE/granite2"
N=2 FIXTURE=granite2 phase5/dist/run_checks.sh
python phase5/dist/prepare.py --architecture olmoe --world 4 --tokens 3 --layers 3 --source portable --out "$CACHE/olmoe4"
N=4 FIXTURE=olmoe4 phase5/dist/run_checks.sh
python phase5/dist/prepare.py --architecture olmoe --world 8 --tokens 2 --layers 2 --source portable --out "$CACHE/olmoe8r"
N=8 FIXTURE=olmoe8r phase5/dist/run_checks.sh
```

[F] On Linux, omit the macOS interface setting or select the actual local interface. The wrapper uses a static IPv4 rendezvous on a single node. Per-rank answers, both orderings and all oracle payloads are retained under the external cache. Pass `REPORT_DIR` to change the summary location. File digests bind each fixture, frozen predictors, source revision and engine to the verification report. The default portable fixture recreates the original two-rank OLMoE manifest byte-for-byte. Larger cases can use `--source checkpoint` with the previous [OLMoE capture](../../phase4/prediction_capture.py) at `RECT_PRED_TRACE/dev/batch00`. Granite can recapture original development examples from the pinned BF16 checkpoint. For independent regeneration, `portable.py` reconstructs a rank-independent raw archive from checked home and expert shards.

## Run on an existing NVIDIA machine

[F] One SM80-or-newer GPU is sufficient for the kernel microbenchmarks. The first NCCL test needs two physical GPUs of the same type on a single host. Four or eight GPUs exercise wider collectives. Full native-oracle OLMoE evaluation transiently materializes all BF16 weights on each device before sharding. Allow at least 24 GiB per GPU for this implementation and enough host RAM for the mmap sources and working set. The small trace benchmark needs substantially less space. Capture the driver, topology and allocator settings with the results. Reuse an authorized existing environment.

```sh
mkdir -p "$HOME/.cache/rectification-phase5"
python -m venv "$HOME/.cache/rectification-phase5/venv"
. "$HOME/.cache/rectification-phase5/venv/bin/activate"
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install 'cupy-cuda12x>=13,<14' transformers==4.48.1 safetensors==0.5.3 pyarrow==20.0.0 'numpy>=2,<3' requests
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1
export CACHE="$HOME/.cache/rectification-phase5" BACKEND=nccl N=2 FIXTURE=olmoe2
mkdir -p "$CACHE"
nvidia-smi -q > "$CACHE/hardware.txt"
nvidia-smi topo -m > "$CACHE/topology.txt"
pip freeze > "$CACHE/python.txt"
# Run the physical parity probe on each GPU type beforehand.
python phase5/cuda_check.py --device cuda --output "$CACHE/cuda-parity.json"
python phase5/dist/prepare.py --architecture olmoe --world 2 --tokens 12 --layers 4 --source portable --out "$CACHE/$FIXTURE"
phase5/dist/run_checks.sh --cuda-gate "$CACHE/cuda-parity.json"
python phase5/bench_cuda.py --gate "$CACHE/cuda-parity.json" --output "$CACHE/cuda-micro.json"
torchrun --standalone --nproc-per-node="$N" phase5/dist/dist_runner.py --backend nccl --fixture "$CACHE/$FIXTURE" --out "$CACHE/trace-bench" --mode bench --cuda-gate "$CACHE/cuda-parity.json" --gate "$CACHE/reports/$FIXTURE-nccl.json" --warmup 10 --reps 40
torchrun --standalone --nproc-per-node="$N" phase5/dist/link.py --backend nccl --width 2048 --gate "$CACHE/reports/$FIXTURE-nccl.json" --output "$CACHE/preallocated-link"
```

[F] `bench_cuda.py` covers 1, 8, 32, 96, 256 and 1,024 synthetic messages at each real width, with the real calibration weights. Extend with `--messages 4096` as memory permits. Synthetic H=4096 supports the nonpredictive arms. Device event p50/p95, all measured samples, first iteration, actual packet throughput, Q8 memory and incremental Torch peaks are retained. Encoding includes quantization, packing and optional history update. Decoding includes unpacking and optional prediction add. The exported-reconstruction measurement records the cost of materializing a diagnostic tensor. Fused-kernel totals cannot assign independent timings to each internal instruction. The optional `--decompose` flag also measures explicit unfused fitted assignment, bit packing, Q8 feedback/commit and arithmetic probes. These diagnostic framework costs cannot be added to decompose fused execution. Profile a narrow case separately to count kernel launches and measure DRAM traffic and occupancy.

```sh
ncu --set full -k 'regex:encode_returns|decode_returns|combine_returns' -c 12 -o "$CACHE/codec-counters" python phase5/bench_cuda.py --candidate shared32_single --width 2048 --messages 96 --warmup 3 --reps 5 --gate "$CACHE/cuda-parity.json" --output "$CACHE/profiled-micro.json"
nsys profile --trace=cuda,nvtx,osrt --sample=none -o "$CACHE/trace-timeline" torchrun --standalone --nproc-per-node=2 phase5/dist/dist_runner.py --backend nccl --fixture "$CACHE/olmoe2" --out "$CACHE/profiled-trace" --mode bench --cuda-gate "$CACHE/cuda-parity.json" --gate "$CACHE/reports/olmoe2-nccl.json" --candidate grouped_bf16 shared32_single --warmup 2 --reps 5
```

[F] The preallocated link benchmark exercises balanced and skewed traffic with known split sizes. It includes direct contiguous BF16 as a low-overhead lower bound and grouped BF16/low-bit packet pitches. The trace benchmark times both real all-to-all legs, count discovery and synchronization, private expert replay, prediction, packing and combination with all frozen arms. Timing uses synchronized wall time and CUDA events, reporting the slowest participating rank per repetition. Individual stage maxima can occur on different ranks. Analyses should use the full critical-path samples and retain rank variability. Serialized application throughput and Torch allocator peaks describe different quantities from physical link/HBM traffic and total device use. Host-controlled expert grouping and count discovery, ancillary allocations and Python launches are included in the prototype. Its implementation has synchronous dependencies and provides a reference point for future overlap/fused EP optimization. The package uses PyTorch all-to-all. DeepEP provides separate production dispatch/combine kernels and would require a dedicated integration and comparative run. [PyTorch collectives](https://docs.pytorch.org/docs/stable/distributed.html) · [Nsight Compute CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) · [DeepEP](https://github.com/deepseek-ai/DeepEP)

## Full-model quality and inference

[F] The home owns entire sequences and their attention/KV state. Global token IDs interleave each rank's local flattened positions. Non-expert model weights are replicated, and each rank retains its contiguous expert partition for live execution. Native Granite top-k softmax and the OLMoE router are recalculated independently at every layer. All benchmarked methods use the same routing, MLP, collectives, predictor semantics and greedy-decode policy appropriate to each algorithm. Ledger state starts fresh at every independent LM call, including each KV-cache decode step. Prompts have equal lengths within a workload, and generation continues for a fixed number of tokens even if EOS appears. Stopped requests, unequal-length batching and continuous serving are additional workloads.

```sh
export ARCH=olmoe N=2 FIXTURE=olmoe2
export CHECKPOINT=/path/to/verified/phase4/bf16/olmoe
export GATE="$CACHE/reports/$FIXTURE-nccl.json"
python phase5/dist/checkpoint.py --architecture "$ARCH" --checkpoint "$CHECKPOINT"
# A document manifest contains {"items":[{"id":...,"text":...}, ...]}.
# Use development for engineering and retain a separate fixed evaluation manifest.
export DOCS=phase5/inputs/validation.json  # generated after the Phase 5 decision freeze
torchrun --standalone --nproc-per-node="$N" phase5/dist/inference.py --architecture "$ARCH" --backend nccl --checkpoint "$CHECKPOINT" --gate "$GATE" --documents "$DOCS" --batch-per-rank 1 --prompt 32 --generate 8 --mode quality --out "$CACHE/live-quality"
torchrun --standalone --nproc-per-node="$N" phase5/dist/inference.py --architecture "$ARCH" --backend nccl --checkpoint "$CHECKPOINT" --gate "$GATE" --documents "$DOCS" --batch-per-rank 1 --prompt 32 --generate 8 --mode bench --quality-gate "$CACHE/live-quality" --out "$CACHE/live-bench" --warmup 5 --reps 20
```

[F] Repeat with Granite, its pinned BF16 cache, its H=1024 gate and separate output directories. The comparison set can be specified using `--candidate`. Quality mode computes native teacher-forced logits, next-token loss and accuracy, routing-set changes and greedy token IDs before sharding. The candidate then runs with live perturbed downstream layers. A raw FP32 return control must reproduce the grouped reference logits exactly. Changing a workload, dependency gate, device or candidate set can require a fresh quality check. Bench mode reports TTFT, inter-token latency, prefill/decode rate, aggregate generated tokens/s, rank-max request p50/p95, per-rank bytes and peak ledger, and peak CUDA allocator memory. Raw per-step and per-rank samples permit recomputation. One timed request comprises prefill through the final generated token. These metrics include programming and scheduling overhead. The eager per-expert implementation is an initial systems benchmark.

[E] Local quality smoke tests used two independent development prompts, eight input tokens per rank and two greedy tokens. This exercises normal sharded inference on both full pretrained models, using the same local operations as the remote harness. Smoke NLL, routing, byte and generation records are per rank in [the results](results). The two-prompt checks establish software behavior. Quality claims require the separate prespecified article-level evaluation. Physical CUDA, NCCL, cross-GPU bandwidth, cluster latency and inference acceleration on NVIDIA hardware remain unmeasured here.

[E] All four low-bit arms transferred 172,400 return bytes per two-request batch, compared with 889,584 for grouped BF16. All four took longer at the median in this loopback run. The largest p95 occurred during rotated dual. Concurrent jobs and fixed candidate ordering confound comparisons of implementation cost. [Raw per-rank measurements and aggregate](results/granite-loopback-bench/summary.json)

| Method | TTFT p50 ms | ITL p50 ms | End-to-end p50 ms | End-to-end p95 ms | Generated tokens/s |
|---|---:|---:|---:|---:|---:|
| grouped_bf16 | 543.0 | 113.6 | 660.5 | 750.6 | 6.06 |
| fitted2 | 772.9 | 185.7 | 981.3 | 1,112.8 | 4.08 |
| rotated2 | 1,158.4 | 337.9 | 1,465.3 | 2,931.5 | 2.73 |
| rotated_dual | 8,897.4 | 4,250.1 | 13,998.1 | 22,119.3 | 0.29 |
| shared32_single | 1,134.7 | 386.9 | 1,517.3 | 1,765.7 | 2.64 |

### Repeat the host-local timing on an idle system

[F] The recorded M4 run used two single-threaded Gloo worker processes, a native BF16 Granite checkpoint, eight prompt tokens and two generated tokens per sequence. It included 3 warmups and 12 measurements per method. Concurrent development and Metal work shared CPU cores and unified memory during collection. Inter-token latency here covers the single incremental KV-cache step after prompt prefill. Sample order and memory contention can affect the relative latencies. For an isolated repeat, close other jobs, run the following quality and timing commands on the same otherwise idle host, and record system load and power settings alongside the JSON.

```sh
export OMP_NUM_THREADS=1 GRANITE_THREADS=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export GLOO_SOCKET_IFNAME=lo0
export GRANITE="$HOME/Library/Caches/rectification-granite-1b"
export GATE="$CACHE/reports/granite2-gloo.json"
python -m torch.distributed.run --nnodes=1 --master-addr=127.0.0.1 --master-port=19465 --nproc-per-node=2 phase5/dist/inference.py --backend gloo --architecture granite --checkpoint "$GRANITE" --gate "$GATE" --prompt 8 --generate 2 --candidate grouped_bf16 fitted2 rotated2 rotated_dual shared32_single --out "$CACHE/granite-live"
python -m torch.distributed.run --nnodes=1 --master-addr=127.0.0.1 --master-port=19465 --nproc-per-node=2 phase5/dist/inference.py --backend gloo --architecture granite --checkpoint "$GRANITE" --gate "$GATE" --prompt 8 --generate 2 --candidate grouped_bf16 fitted2 rotated2 rotated_dual shared32_single --mode bench --warmup 3 --reps 12 --quality-gate "$CACHE/granite-live" --out "$CACHE/granite-bench"
python phase5/dist/bench_summary.py --input "$CACHE/granite-bench" --output "$CACHE/granite-bench/summary.json" --notes "Document the actual host load and power setting here."
```
