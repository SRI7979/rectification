# Reproducing the deterministic predictor

[F] Run from the repository root with the same BF16 OLMoE and Granite weight shards and development activation traces as Phase 6. The predictor fit files in Phase 4 are sufficient for converting the shared factors; the correctness fixture additionally uses the archived routed development activations. The complete quality smoke requires the original language-model weights. Separate model loading from GPU timing on this 16 GiB M4. Use new output paths in a working copy. [Exact output specification](ARITHMETIC.md) · [Frozen WP3 design](PROTOCOL.md)

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
py="$HOME/Library/Caches/errorledger-env/bin/python"
for model in granite olmoe; do
  caffeinate -i "$py" -B phase7/integer/development.py "$model" --output "/tmp/wp3-dev-$model.json"
done
reg=phase7/design/freeze.json
"$py" -B phase7/integer/exact.py --registration "$reg" --output /tmp/wp3-exact.json
caffeinate -i "$py" -B phase7/integer/bench.py --registration "$reg" --output /tmp/wp3-timing.json
"$py" -B phase7/integer/verify.py
```

[F] The floating-point timing reference uses the Phase 6 MPS GEMM and bias paths with resident V/U converted ahead of inference. A native SIMD group visits the decoded route IDs in ascending order online, as in the frozen CPU latent accumulation. The integer kernels use resident signed bytes and fixed exponents. Each sender scores one input per remote message. Each home can project its retained unique token inputs once and index the resulting latents by message. Both sides materialize separate full-width predictions. The device events include activation conversion and all online prediction stages. The reference implementation walking all expert rows on CPU is appropriate for scientific quality scoring and independent correctness checks. Hardware results here apply to the actual M4 kernels, widths, recorded shapes and local power/scheduler conditions. [Bench implementation](bench.py) · [Replayable checks](verify.py)

[F] If the registered identity and latency gates both qualify on the local WP1 failure branch, `confirmation.py` verifies the hardware receipts before opening a model and uses exactly the first 2,360 frozen titles for each architecture. Each eight-article record is written atomically and verified on resume. Run `python -B phase7/integer/confirmation.py olmoe`, then the same command with `granite` and `analyze`. Inference requires complete paired targets on both models, one-sided α=.025 on each, and both the t and article bootstrap upper bounds at or below .003 nat per token. Hardware failure closes this path. A WP1 success retains the WP2 user handoff before any subsequent work. [Fixed-panel scorer and inference](confirmation.py)
