# Protocol and measured execution paths

[F] Each home holds the routed token and its dispatch plan. It sends one BF16 hidden vector per active remote expert rank, that rank's selected expert IDs and their BF16 gate weights. A remote rank computes its own experts, multiplies their outputs by the gates in model precision, sums the group in FP32, then rounds the grouped output to BF16. A local group follows the same rounding convention. This accounts for the distinct grouped-BF16 control. Remote sender and home both have the operands needed by the shared predictor.

[D] With hidden x, gate weights gᵢ and selected local experts i, the predictor has the form

```
p = Σᵢ gᵢ bᵢ + (Σᵢ gᵢ ((x V) Cᵢ)) U
u = y − α p_sender + γ history
r = u − decode(encode(u))
ŷ = decode(received_packet) + α p_home
```

[D] The binary energy decision accepts prediction when 2〈y,p〉 ≥ ‖p‖². This compares residual energies before quantization. Adaptive code stores α in the return header. A sender-only decision leaves the home free of the expert weights and true y. A single history stores a compact quantization of β history + (1−β)r. The dual adaptation retains two independent q8 histories with decays 0.7 and 0.3, then blends them with weights 0.35 and 0.65. The frozen temporal gain is 0.75. Quantization also applies to history storage. Routing and interpolation are recomputed at every subsequent layer for each candidate. Independent forwards, including successive autoregressive forward calls, start with fresh compensation state.

[F] The fitted encoder first assigns codes using the observed range, fits least-squares slope to those assignments, rounds the slope to FP16, derives and rounds the intercept, then reassigns the two-bit codes. Correct comparison requires rounding at these stages, preserving gate/group arithmetic, charging both metadata fields, and using identical expert placement. The signed 3-bit codec and codebook-based two-bit rotation have separate metadata and transforms. [Reference encoder](../phase3/codec.py) · [Metal implementation](metal/codec.metal) · [CUDA implementation](cuda/returns.cu)

| Execution | Actual computation | Measured outcome |
|---|---|---|
| CPU reference, real checkpoints | Token paths evolve through all language-model layers. Enforces decentralized information restrictions inside one process. | Model quality, bytes, state, bypass attribution |
| M4 resident kernels | Physically packed Metal encode, state, prediction and fused receive on one GPU with independent endpoint buffers | GPU p50/p95, host synchronization, capacity |
| CPU model with Metal return path | CPU attention and expert modules, real Metal send/receive simulation, perturbed next layers | PPL, logits, routing, choices, greedy generation |
| Granite model and KV cache on MPS | Real BF16 attention and experts execute on the GPU. CPU stages routing operands and buffers for the custom Metal return queue. | Synchronized request latency, TTFT, ITL, explicit staging and allocation snapshots on two development prompts |
| Local CPU/Gloo processes | Independently owned expert modules, serialized dispatch/return buffers, variable splits, count exchange and real CPU transport | Byte correctness, sampled live serving on loopback |
| Offline CUDA + scheduled lane simulation | Compile actual device source to PTX and exercise the same arithmetic via host lane emulation | Compilation and numerical evidence on CPU |
| NVIDIA CUDA + NCCL | Runnable remote correctness, per-device kernels, sharded model and collectives | Requires an available NVIDIA allocation |

[F] Here CPU/Gloo and single-device Metal are separate implementations of the protocol. Hiding an owner's prediction behind remote work, compressing dispatch, overlap at chunk granularity, and eliminating hidden copies require their own deployment measurements. No cross-rank transfer is inferred from a Metal buffer timestamp. [Distributed protocol](dist/README.md) · [Hardware inventory](HARDWARE.md)
