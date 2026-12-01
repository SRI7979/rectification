# Joint FP8 dispatch and return on two ranks

**[E] On two M4 CPU processes, joint FP8 used 49.0% fewer application bytes per remote pair at width 2,048 and took longer at all ten measured message shapes.** Balanced 512-record requests took 58.69 ms at the median with joint FP8, 43.55 ms with matched packed BF16 and 40.77 ms with a contiguous BF16 control. These numbers describe an isolated-process Gloo protocol on one host, with synthetic rank-private experts. GPU latency, collective link counters and production throughput require separate measurements. The model-quality experiments use real checkpoints and real routing. [Raw samples and gates](fp8_joint_gloo.json) · [Implementation](fp8_joint.py) · [Independent report check](fp8_joint_audit.py)

| Hidden width | Records per home | Packed BF16 p50 / p95 ms | Joint FP8 p50 / p95 ms | Contiguous BF16 p50 / p95 ms |
|---:|---:|---:|---:|---:|
| 1,024 | 1 | 0.46 / 0.83 | 0.53 / 0.77 | 0.32 / 0.65 |
| 1,024 | 128 | 6.26 / 7.02 | 7.13 / 8.79 | 5.06 / 6.23 |
| 1,024 | 512 | 17.40 / 26.03 | 22.32 / 27.42 | 16.03 / 21.07 |
| 2,048 | 1 | 0.72 / 0.92 | 1.00 / 1.19 | 0.60 / 0.71 |
| 2,048 | 128 | 10.20 / 12.20 | 13.96 / 16.49 | 10.04 / 12.18 |
| 2,048 | 512 | 43.55 / 52.53 | 58.69 / 68.48 | 40.77 / 48.12 |

[E] The table shows full-path rank-maximum times for balanced traffic. Raw data also cover 128:16 and 512:64 directional skews. At width 2,048, paired median FP8-minus-packed-BF16 differences at 1, 128 and 512 balanced records were +0.33 ms [0.23, 0.37], +3.93 ms [2.83, 4.46] and +12.23 ms [9.30, 19.49]. Brackets give nominal 95% paired block-bootstrap intervals for these host runs. Each shape uses three warmups and twelve interleaved measured blocks. The three methods rotate positions in randomized triples. Both ranks contribute to every critical-path maximum. The 30 timed cells contain 360 rank-max samples. CPU scheduling, contention from concurrent research and software version limit portability. [Paired samples](fp8_joint_gloo.json)

## What the methods execute

[F] A home rank dispatches a BF16 activation or its FP8 packet to the remote expert owner. The remote rank decodes, evaluates two private width-32 ReLU MLPs in BF16, multiplies by each BF16 gate, groups contributions in FP32, casts to BF16 and packs the return. The home evaluates a local BF16 expert from its original activation and combines the received group by token ID. Independent ranks exchange actual tensors on both legs. The synthetic placement assigns two experts at each remote owner for every active token. No pretrained routing trace or learned predictor enters these timings. [Protocol](fp8_joint.py)

[F] Both framed methods preallocate contiguous communication buffers and reuse the same known routing schedule, metadata templates and private weights. Their measured path includes packing each live activation and return, both collectives, sender decode, remote and local experts and final assembly. The matched BF16 decoder views aligned payloads directly. The **contiguous BF16 control** gives both endpoints the entire static schedule, IDs, gates and output order for free, sends BF16 tensors directly and consumes ordered incoming rows. Its final BF16 outputs matched the framed BF16 outputs bit for bit on every qualification case. Dynamic routing discovery would add work and traffic in a serving system. [Source and reference checks](fp8_joint.py)

[F] The FP8 payload has one E4M3FN byte per activation coordinate and one FP16 scale per 128 coordinates. The rounded scale is max(abs(x))/448, with a minimum of 2⁻²⁴ and unit scale for all-zero blocks. Quantization rounds to nearest even and saturates at ±448. Each dispatch adds a 16-byte header, two uint8 IDs and two BF16 gates. Each return adds a 16-byte header. At width 2,048 the packed BF16 pair uses 4,118 + 4,112 bytes, FP8 uses 2,102 + 2,096 and contiguous BF16 uses 4,096 + 4,096. No ledger is allocated. The variable-split sizes are known in advance. User-buffer totals exclude collective framing and NIC traffic. The codec uses device-local Torch operations and BF16 MLPs. Production fused FP8 dataflows and FP8 tensor-core MLPs require dedicated comparisons. [Format and low-bit model study](../sideinfo/REPORT.md)

[E] All 84 gate cells passed before timing. Tests covered normal and reversed arrival, two-sided balanced, 8:1 skew and one-sided zero-length traffic. Repeated equivalent layouts at one record were omitted. A separate host NumPy decoder constructs the E4M3FN grid and encodes the expected headers, parameters and codes without Torch’s FP8 cast. Cases include positive and negative zero, exact ties, subnormal values and all-zero blocks. Receivers verify the actual full incoming dispatch bytes, decoded activations, weighted remote expert output, returning payload, token association and final BF16 output. The remote copy of the independent decoded oracle crosses a separate correctness-only collective. Each method checked 16,229,376 final coordinates across the two ranks. [Audit](fp8_joint_audit.py)

[E] At width 2,048 and 512 balanced records, median rank-max FP8 dispatch packing and return packing took 4.85 and 5.36 ms, respectively, while packed BF16 took 0.18 and 0.15 ms. FP8 return exchange took 1.48 ms versus 2.47 ms for BF16. Stage maxima and medians can come from different ranks and repetitions. The CPU run already includes both conversion costs; the net result depends on the target interconnect and device kernels. [Stage samples](fp8_joint_gloo.json)

## Reproduction

[F] Run from the repository root. A fresh path protects existing evidence. The local command pins the Gloo rendezvous to loopback on macOS. Linux loopback uses `lo` if an explicit interface is needed.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
runroot=$(mktemp -d)
GLOO_SOCKET_IFNAME=lo0 torchrun --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port=57043 --nproc-per-node=2 phase6/nvidia/fp8_joint.py --backend gloo --width 1024 2048 --messages 1 128 512 --warmup 3 --reps 12 --output "$runroot/joint-gloo.json"
python -B phase6/nvidia/fp8_joint_audit.py "$runroot/joint-gloo.json"
```

[F] On an already authorized pair of matching SM80+ NVIDIA devices with BF16, NCCL and a Torch build supporting E4M3FN, the same program packs and decodes on each active device. Unique GPU UUIDs and device names are checked. Preserve the machine topology and driver alongside the JSON. The first invocation qualifies actual target-device bytes. The second requalifies the requested shapes before timing. CUDA events delimit device stages; the full host interval synchronizes streams at the end. No CPU reference work or digest gathering enters measured intervals.

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
runroot=$(mktemp -d)
nvidia-smi topo -m > "$runroot/topology.txt"
nvidia-smi -q > "$runroot/devices.txt"
torchrun --standalone --nproc-per-node=2 phase6/nvidia/fp8_joint.py --backend nccl --gates-only --width 1024 2048 --messages 1 128 512 --output "$runroot/joint-nccl-gate.json"
python -B phase6/nvidia/fp8_joint_audit.py "$runroot/joint-nccl-gate.json"
torchrun --standalone --nproc-per-node=2 phase6/nvidia/fp8_joint.py --backend nccl --width 1024 2048 --messages 1 128 512 --warmup 12 --reps 33 --output "$runroot/joint-nccl-timing.json"
python -B phase6/nvidia/fp8_joint_audit.py "$runroot/joint-nccl-timing.json"
```
