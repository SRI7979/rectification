# Phase 8 Metal results

[F] Both finalists missed the preregistered M4 latency threshold at 1,024 remote token/owner pairs. Every finalist and comparator passed the byte and numerical audit across all 40 layers and three workload sizes. Granite A1 uses ordinary quantization on all layers, so the matched comparison is identical by construction. [Protocol](PROTOCOL.md) [Frozen schedules](../design/metal-final.json)

| Model | Finalist | Primary device µs | Finalist device µs | Ordinary device µs | Paired finalist − primary µs | Upper 95% µs | Finalist host µs |
|---|---|---:|---:|---:|---:|---:|---:|
| olmoe | R1 | 1155.40 | 1513.31 | 1274.58 | +359.77 | +361.48 | 1788.03 |
| granite | A1 | 615.61 | 681.54 | 681.54 | +64.69 | +65.92 | 966.79 |

[F] Each value is the median of 31 rounds, first summing paired layer measurements with weights proportional to development BF16 remote-message counts. Each pair shares a fixed workload and randomized arm order. Hardware timestamps bracket both legs, both applicable predictors, real variable-length native records, and grouped combine. Host time brackets submission and synchronization. Other operating-system activity was possible. Uncompressed expert work, allocation, static sparse routing plans and all networking are outside the timed region. [OLMoE paired samples](results/final/olmoe/aggregate-n1024.json) [Granite paired samples](results/final/granite/aggregate-n1024.json)

## Development baselines

[D] Median M4 device microseconds on actual layer 5 captures. The eight methods were randomized within each of eleven measured rounds. Totals for individual wire buffers, routing metadata, hashes, per-coordinate parity and host times are recorded separately for every workload. The archived BF16 expert outputs supply the gate-weighted return operands here. Full model scoring recomputes experts and downstream routes. [OLMoE records](results/baseline/olmoe/) [Granite records](results/baseline/granite/)

| Method | OLMoE 8 | OLMoE 96 | OLMoE 1,024 | Granite 8 | Granite 96 | Granite 1,024 |
|---|---:|---:|---:|---:|---:|---:|
| bf16_grouped | 18.6 | 57.1 | 818.0 | 59.6 | 42.5 | 387.0 |
| fp8_fp8 | 21.2 | 105.5 | 1037.0 | 70.3 | 75.2 | 537.9 |
| nv4_nv4 | 38.0 | 138.3 | 1451.2 | 117.3 | 103.7 | 741.0 |
| mx4_mx4 | 21.5 | 109.5 | 1085.1 | 72.6 | 79.2 | 569.2 |
| int4_int4 | 21.4 | 104.6 | 1056.0 | 71.7 | 74.9 | 553.9 |
| fp8_ordinary4 | 24.0 | 128.8 | 1275.0 | 80.8 | 91.2 | 671.7 |
| fp8_pred4 | 123.3 | 400.5 | 2655.2 | 338.7 | 299.9 | 1393.4 |
| fp8_pred_cr4 | 124.0 | 419.1 | 2879.1 | 343.0 | 307.8 | 1510.2 |

[D] The scalar-codec CPU oracle matched every GPU return byte on identical input operands. At 1,024 Granite messages the independent FP32 shared predictor changed one transmitted byte relative to the end-to-end CPU pipeline, with no final coordinate outside tolerance on the first visit. The second q8 feedback visit exceeded final-coordinate tolerance on both models. The affected development baseline timings are descriptive. All frozen finalists avoided that mismatch. [Scalar boundary receipts](results/boundaries.json) [Audit logic](audit.py)

## Entropy and selective-prediction screens

[D] rANS uses one byte-renormalized 32-bit stream per return. The device encodes four bits of input per symbol, computes variable record extents, prefix-sums them, packs an actual contiguous output, checks termination and decodes back to nibbles. Isolated times use the 32 real archived symbol rows per layer-5 condition expanded cyclically to the specified workloads. The fitted-parameter block has the exact physical extent and opaque synthetic metadata contents in this isolated test. [All four code streams](results/rans.json)

| Model | Predictive fixed-step E2 µs | Fixed-width predictive µs | Paired median penalty µs | Upper 95% µs |
|---|---:|---:|---:|---:|
| olmoe | 4527.16 | 2673.96 | +1858.09 | +1864.50 |
| granite | 2443.22 | 1458.84 | +983.21 | +992.40 |

[D] The integrated E2 gate uses real routed operands on each of 40 layers at 1,024 messages and includes dispatch, both independent shared32 predictions, the calibrated step, variable-length coding, home reconstruction and combine. Every complete GPU return byte string matched the independent C++ encoder given the GPU innovation. A preliminary diagnostic used a provisional header flag. The registered gate uses the physical scored header and remeasured all 40 layers. [Official gate](entropy_gate.json) [Diagnostic provenance](results/entropy_gate_header_diagnostic/README.md)

[D] The OLMoE finalist's tested route-only prediction path also reconstructs the owner activation, a step that its gate-weighted mean could omit. Both predictor endpoints materialize full-width outputs. Other implementations could reduce this overhead. A different fusion or collective could also change the ordinary comparison. The timing gate characterizes this implementation on one Apple M4. [Selective geometry estimates](results/screen/) [Runtime](runtime.py) [Packed kernels](wire.metal)
