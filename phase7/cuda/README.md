# WP6 · Fitted-codec reproducibility

[E] The inherited final strict-failure examples were different serialized FP16 fit parameters. OLMoE's signed rotated three-bit stateless path changed the group-29 intercept at token 6, sender 5, layer 3. Granite's unrotated group-32 four-bit feedback path changed the group-2 slope at the same token, sender and layer. In both cases all quantized payload codes at the offending group agreed. Either change nevertheless moved one combined BF16 coordinate beyond the historical model tolerance. [Instrumented examples](diagnosis.json) · [Original ordered kernel](../../phase6/nvidia/fit_boundary.cuh)

[E] The old ordered fitter used an eight-lane horizontal FP32 reduction. On the local pinned PyTorch 2.7.1 CPU, an isolated synthetic test of the four-lane, four-accumulator reduction matched all 512 group-32 and 512 group-64 reference sums. The eight-lane version differed in 374 and 348, respectively. This isolates a concrete implementation discrepancy. It does not establish that adopting four lanes clears the codec's captured-operand tests or transfers across architectures. The revised source ties its order to this measured reference. Offline LLVM compilation accepted all three entry points in 16 PTX modules covering the unique specializations on SM80 and SM90. Each module has a PTX digest. [Sum probe](sum_probe.json) · [CUDA source patch](reduce4.cuh) · [Offline compilation](offline.json) · [Test panel and unchanged thresholds](TESTS.md)

[F] The portable challenge stores the independent Apple reference's inputs, sender and receiver predictions, packets, decoded outputs, group sums and active feedback state on the two inherited disjoint failures. Its two files contain 41 OLMoE and 35 Granite returning remote pairs on layers 2 and 3. The independent floating sender and home predictions agree bit-for-bit on all 239,616 FP32 coordinates in these fixtures. Changing predictor arithmetic cannot account for the original fitter's same-operand wire differences. This distinguishes a device implementation discrepancy from a change of CPU oracle across machines. The challenge uses only the historical scalar codec to generate the files. The registered wider screen includes all 14 original and Phase 7 codec arms on the historical and later-layer panels, including reset and recurrence tests. [Pinned challenge](golden/manifest.json) · [Reference and replay](golden.py)

[D] At coordinate j of a reference BF16 combined row y, the inherited allowance is `max(nextafter(abs(y[j]),+∞)−abs(y[j]), 3e−7) + 3e−6 × max(abs(y))`, where the adjacent-value step is taken in BF16. The strict screen requires zero coordinates outside this bound, decoded relative RMS ≤ 0.001 and q8-history relative RMS ≤ 0.12. It checks serialized headers, finite outputs and reset reproducibility. The Phase 7 repair additionally requires every serialized byte to agree on the registered cases. Independent replay of the emitted packet checks the decoder against the original FP32 codec. [Inherited comparisons](../../phase6/nvidia/rate_bench.py) · [Audit](verify.py)

## Reproduction

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
PY="$HOME/Library/Caches/errorledger-env/bin/python"
"$PY" -B phase7/cuda/repair.py probe --output /tmp/rect7_sum_probe.json
PYTHONPATH="$HOME/Library/Caches/rectification-phase5/offline-llvm" \
  "$PY" -B phase7/cuda/repair.py offline --output /tmp/rect7_offline.json
```

[F] After the registered WP1 FAIL decision, run the complete host screen and check the two portable reference cases. Pass the real terminal JSON path to the challenge.

```sh
"$PY" -B phase7/cuda/repair.py screen --device cpu --output phase7/cuda/host.json
"$PY" -B phase7/cuda/golden.py check --device cpu --wp1-decision "$WP1_TERMINAL" \
  --output phase7/cuda/golden_host.json
```

[F] For a separately approved real NVIDIA device, launch the portable challenge and the full fixture screen on the same validated device ordinal, supplying its Phase 6 source-identical device gate. Report launch identity, source, dimensions, exact output and packet deltas. The portable challenge supplies fixed Apple endpoint operands, so it addresses the return codec arithmetic only. A full live path also requires distributed rank/transport and predictor endpoint checks. GPU elapsed time and on-network benefit remain unmeasured until physical execution. [Historical gating](../../phase6/nvidia/fit_boundary.py)
