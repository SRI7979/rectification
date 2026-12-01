# Metal implementation and measurement

[F] Ten frozen codecs run as Metal compute kernels. The BF16 control indexes contiguous BF16 return payloads. The fitted encoder uses FP32 input, fit and reassignment after rounding the slope and intercept to FP16. An entire 32-channel group occupies a SIMD group. The rotated ordinary/dual encoder uses a 32-point butterfly and a 16-channel scale and calibrated codebook. The three-bit path uses a signed 128-point butterfly, 256-channel groups and a genuinely packed 3-bit stream. On receipt, the fused decoder gathers present senders in rank order, adds local BF16 groups in FP32 and rounds the result to BF16. An independent per-message decoder supports cross-backend tests. [Shader](codec.metal) · [Frozen reference](../../phase3/codec.py)

[F] Each message begins with the historical little-endian 16-byte header. Token, sender, home, layer, format, scale width, hidden width and flags are serialized. In a job using prediction, bit 2 bypasses and bit 3 applies a half prediction. Invariant routing/table construction occurs outside the timed GPU kernel on one device. In the distributed harness the receiver instead rebuilds its associations from received headers. Two predict stages consume independent copies of their endpoint operands. The receiver learns the sender's reliability decision from the return header. Whole-process isolation, independently reconstructed dispatch and actual collective payloads are tested separately. [Resident fixtures](cases.py) · [Independent protocol](../dist/README.md)

[F] OLMoE and Granite measurements use real layer-5 captures from the development set. BF16 gate weighting precedes sender grouping. Distinct expert group members, actual hidden states and BF16 gates survive the replay. The home index is token modulo eight. Batches of a specified message count stop after the last requested remote sender. The high-throughput tests repeat captured tokens with new state keys where necessary. The complete traced model experiments handle every real group, including padding and local groups. The reported microbenchmark duration excludes expert execution, CPU list creation and resource construction.

[E] Tests cover zero vectors, constant groups, a mixed ramp, real signals, three visits to independent ledger rows, single/dual q8 updates, full/half/bypassed prediction, byte headers, sender/receiver predictor agreement, reordered packets and fused sum parity. The two rotated implementations use different valid orders of FP32 summation. An exactly or nearly tied coefficient can cross a code boundary. The tables retain a frozen dense reference *and* an independent butterfly reference, same-wire decode error, and the larger constructed-ramp discrepancy. The maximum dense-reference discrepancy, including the adversarial inputs, is 0.0846 relative RMS. On the unmodified real fixture rows the maximum is 0.00301. Same-wire decoding differs by at most 1.95×10⁻⁷ relative RMS. Later router changes can amplify arithmetic differences. They are measured again in full inference. [All gate records](../results/metal_check.json) · [Same-input layer tests](../results/same_input)

[F] Resident benchmarks warm each stage six times, record 31 completed command buffers and report GPU plus synchronized host p50 and p95. Each full predictive path has three sender kernels, three home kernels, an encoder and a fused receiver combine. The complete path always executes both predictions. Isolated predictive codec-only results in the initial sweep used zeroed prediction buffers. Use the populated-prediction measurements for encode, decode and combine in component comparisons. Timings of fused stateful kernels reuse one allocation and advance history on repeated identical returns to measure sustained maintenance. All independent model forward passes allocate fresh history. Diagnostic stages materialize intermediates to isolate arithmetic; summing those times would charge extra memory passes. A reported first component observation follows correctness checks and cannot measure process cold start. [Full sweep](../results/metal) · [Populated predictive components](../results/metal_warm) · [Isolated arithmetic](../results/stages)

[F] The alternatives include an FP32 8×8 SIMD-matrix tiled projection, a transposed dot product, lower shared ranks, inline q8 predictor reconstruction with BF16 rounding and a sender energy decision. Home and sender project each available token once per endpoint and sum gated latent coefficients before the shared output projection. Extra gate reduction and packet signaling are included in candidate timings. Quantized predictor weights include their FP16 scale array and expert bias. The fixture allocates extra testing buffers and two independent endpoint parameter copies at one layer. Runtime peak memory for a deployed job includes all required layer parameters, histories and concurrently live workspaces. [Alternative timings](../results/variants) · [Tiled timings](../results/tiled) · [Admitted candidates](../results/challenger)

[F] For full quality tests PyTorch computes the frozen attention, real experts and subsequent routers on CPU. At each layer BF16 grouped contributions and dispatch information are staged on Metal, the whole return path executes, and its output feeds the next model layer. Hybrid host times include staging/allocations and share local resources with other study jobs. Greedy generation recomputes the prefix. The separate distributed model runner supports KV caching. The primary systems endpoint on this GPU is resident codec latency. [Full-model adapter](model.py) · [Distributed inference](../dist/inference.py)

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
python phase5/metal/check.py
python phase5/metal/bench.py
python phase5/metal/warm_components.py
python phase5/metal/optimized.py
python phase5/metal/variants.py
python phase5/metal/components.py
python phase5/metal/stream.py
python phase5/metal/trajectory.py
# The following commands require the sealed development decisions and distinct validation manifest.
python phase5/metal/challenger.py
for m in olmoe granite; do python phase5/metal/model.py "$m" score; python phase5/metal/model.py "$m" greedy; done
```

[F] The quality run also uses a layer-major scheduler to keep the current expert weights resident while each candidate advances an independent hidden state. Both architectures passed exact comparisons against the normal Hugging Face entry point on two unequal-length development inputs for native, grouped Metal, predictive CPU and predictive Metal. Logits, top-eight routing IDs and per-layer buffer accounting agreed. Completed arm-major outputs were kept. The generation runner batches two prompts and groups only identical prefixes for shared model paging. Host timing for staged arms is active interleaved compute; it cannot measure dedicated serving latency. [Scheduler](staged.py) · [OLMoE equality check](staged-validation-olmoe.json) · [Granite equality check](staged-validation-granite.json)

```sh
for m in olmoe granite; do
  python phase5/metal/staged.py "$m" validate
  python phase5/metal/staged.py "$m" score --start-batch 0 --end-batch 6
  python phase5/metal/greedy.py "$m"
done
python phase5/metal/arc.py
```
