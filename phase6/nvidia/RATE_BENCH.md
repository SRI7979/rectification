# Matched high-rate CUDA return-path benchmark

[F] The physical campaign first runs an untimed recurrent screen **on every participating GPU**, including in gates-only mode. Each ordinal tests two recurrent pairs, all distinct recurrent pairs from layers 0–1 and the independent set from layers 2–3. The CPU reference maintains its own history. Eligibility is the intersection over all panels, participating GPUs and the architecture's rank test. A failure excludes the method from timing on that campaign. The subsequent live check can further restrict the pool. High-rate overlap timings use only the model width that qualified. The separate 7,168-wide synthetic controls cover grouped BF16 and, at two ranks, ordinary joint FP8 with its own numerical qualification. [Physical eligibility code](recurrent_gate.py) · [Campaign](campaign.py)

[F] The launcher covers rotated fitted 3-bit group 64 with and without stateless prediction, and unrotated fitted group 32 at both three and four bits with ordinary quantization and single-history prediction. It restricts timed candidates to those in a passing CUDA rank gate for the architecture and checks the selected GPU’s physical codec gate. Two same-width checks compare the actual branch with the dense CPU oracle before each width’s timings. One uses the first two recurring remote pairs and one checks every distinct recurring pair in the portable capture. Numerical compatibility can depend on the matrix shape. Defaults are 1, 8, 96, 1,024 and 4,096 remote records at both dimensions, subject to the installed gates. Each arm retains all wire headers, packed codes and FP16 parameters. Comparison groups have identical stride at a fixed rate. [Runner](rate_bench.py)

[F] Inputs are the pinned BF16 Granite and OLMoE portable development captures. The runner selects token–sender pairs active in both layers 0 and 1 of an eight-way placement, then tiles their original hidden states, expert IDs, gates, grouped outputs and frozen predictor parameters to the desired shape. Tiled pairs receive fresh token IDs that preserve their original home assignment. Each retained home combines its local expert output and the selected remote returns. The largest batch measures repeated captured inputs. The benchmark uses one accelerator and excludes physical dispatch, expert MLP execution and transport.

[F] Stateless arms have one condition. Stateful arms have separate cold and revisited conditions. The latter restores a q8 bank produced by the **preceding real layer**. State reset and restoration, weights, the snapshot, route construction and traffic allocation for the input fixture are outside the event interval. The measured path recomputes independent sender and home predictions from their BF16 operands, encodes and updates the current state, then decodes and combines to BF16. Predictor weight casts inside the original rank arithmetic are charged. Events are interleaved in a reproducible random order by arm and ledger condition, followed by synchronization at every sample. The output records all raw stage and complete-path timing samples plus the peak additional allocator observation. Stream elapsed time can include idle time between kernels.

[F] Results include medians and 95th percentiles, actual packed return bytes, active ledger capacity and peak additional Torch allocations above the iteration starting point. The register of raw event times records all five stage/complete measurements. The incremental peak is the maximum observed across retained repetitions. It excludes resident weights, CuPy context overhead and non-Torch driver allocations. The two-layer width check measures same-packet decode, reset determinism, residual, returned output and q8 history against the CPU implementation before timing. The compiled-codec screen records a relative decoded residual allowance of 0.015 and a q8 bank allowance of 0.12. This local microbenchmark then requires relative decoded RMS ≤0.001 on each of the two captured layers, agreement within the rank oracle’s one-local-BF16-ULP plus rounding allowance at every output coordinate, and successful reset and same-packet decode on both tested shape panels. Only arms passing these checks and the independently run physical rank gate enter timed comparisons. The result retains explicit eligible/rejected names and underlying observations per architecture. CPU translation and physical CUDA have separate gate decisions.

[F] The optional precision probe uses 96 tiled records at the same width and compares strict FP32, permitted TF32 and explicitly BF16 GEMMs with FP32 gated accumulation. It reports endpoint disagreement, second-layer wire changes and relative BF16 output RMS for each eligible predictive arm. The launch records Torch policy, environment overrides and GPU identity. TF32 permission and BF16 operand types do not identify the selected GPU instruction mix. Confirm actual tensor-core use with a hardware profiler. These diagnostic policies have no full-model quality or latency qualification.

```sh
# Plan only. No CUDA allocation.
python -B phase6/nvidia/rate_bench.py

# Host compilation of the same kernel text and CPU oracle, both widths, no timings.
python -B phase6/nvidia/rate_bench.py --host-check --output /tmp/rate-host.json

# On a previously authorized CUDA host, substitute the existing physical gate files.
python -B phase6/nvidia/rate_bench.py --run --device-gate GPU0_GATE.json \
  --rank-gate OLMOE_RANK_GATE.json --architectures olmoe \
  --candidate p3_ordinary shared32_p3_stateless fit4_ordinary shared32_fit4_single \
  --tf32-probe --output /tmp/olmoe-rate-new.json
```

[E] The M4 host check is an instruction-level translation of the CUDA kernels against real two-layer inputs. Physical CUDA timings and tensor-core evidence require a CUDA device. [Host record](rate_host.json)

## Captured host-source screen

[E] Six high-rate paths were checked at both widths, using the two-record slice and all unique adjacent-layer revisits. Nine of twelve architecture/arm combinations met both panels’ strict thresholds. The table records the three rejected **compiled-source host translations**. Each tested receiver decoded its own emitted packet within the independent same-packet tolerance. Differences arose against the dense scalar reference encoding of the same input and history. Real-device eligibility is recomputed from the physical gate and the same-width panels.

| Model and arm | Panel and layer | Differing wire bytes | Decoded residual relative RMS | Combined output coordinates outside tolerance |
|---|---|---:|---:|---:|
| OLMoE ordinary rotated fitted 3-bit | 2 pairs, layer 1 | 5 | 0.003029 | 128 of 2,048 |
| OLMoE ordinary rotated fitted 3-bit | 37 pairs, layer 1 | 5 | 0.002115 | 128 of 24,576 |
| OLMoE stateless shared32 rotated fitted 3-bit | 37 pairs, layer 0 | 2 | 0.0000085 | 1 of 24,576 |
| Granite shared32 fitted 4-bit single history | 39 pairs, layer 1 | 2 | 0.0000040 | 1 of 10,240 |

[F] The two latter rows correspond to the high-rate panel’s frozen primary configurations. The dense CPU quality study, the distributed CPU rank checks, the compiled-source host check and physical CUDA qualification use different implementations and test different properties. Shared predictor agreement at sender and receiver does not ensure identical codec threshold decisions.

[E] A separate ordered arithmetic experiment repaired all of these initial examples. Both predictive primaries failed a disjoint-layer check. The ordered repair stopped there. [Frozen engineering decision](FIT_BOUNDARY.md)

[E] The campaign's untimed screen was also run with the original compiled-source host translation. All six arms passed layers 2–3 on 41 recurring OLMoE pairs and 35 Granite pairs. The intersection over all tested layers still rejected the three entries above because of their earlier failures. Qualification depends on the input and the specific kernel implementation. [OLMoE panels](recurrent_host_olmoe.json) · [Granite panels](recurrent_host_granite.json)
