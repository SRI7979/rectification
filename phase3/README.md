# Every Bit Counts · Phase 3

Start with the [technical report](REPORT.md), [confirmation tables](results/TABLES.md), [negative results](NEGATIVE_RESULTS.md) and [experiment registry](results/registry.json). This directory contains the advanced Causal Rectification experiments. The January OLMoE experiments reuse the pilot's pinned BF16 weight cache and live expert dispatcher. [Research protocol](PROTOCOL.md) · [Prior work](PRIOR_WORK.md) · [253-file baseline manifest](baseline.sha256.json)

## Reproduction

Use the existing M4 Python environment or the pinned Transformers 4.48.1 and PyTorch 2.7.1 dependencies from the pilot. Results come from CPU execution, with a fixed deterministic transform seed and four model threads. Fresh output paths preserve the evidence distributed here. The capture, oracle and mechanism scripts accept their own output options (see their linked reports). Execute from the repository root.

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
PY="$HOME/Library/Caches/errorledger-env/bin/python"
export RECT_CACHE="$HOME/Library/Caches/errorledger-olmoe"
export RECT_RUN="$PWD/phase3-repeat"
"$PY" phase3/calibrate.py
"$PY" phase3/test_codec.py
"$PY" phase3/test_trace.py
"$PY" phase3/test_layers.py
"$PY" phase3/stages.py screen
"$PY" phase3/stages.py expanded
"$PY" phase3/stages.py ranks
"$PY" phase3/mixed.py
"$PY" phase3/confirm.py freeze
"$PY" phase3/confirm.py evaluate
"$PY" phase3/analysis.py
"$PY" phase3/plot.py
"$PY" phase3/verify.py
```

Calibration reads the archived trace. A repeat can regenerate it independently with the capture script and verify the tensor values and provenance. The confirmation program verifies input checkpoint hashes, sealed sources, development evidence and older baselines before loading examples. It rejects changes after freezing. Each model run writes token-weighted loss sums and routing, traffic and timing measurements by window. The result directory stores the exact token IDs and article or item identifiers. Paired analysis uses identical resamples for each arm. The seed sets are fixed. New calibration and replay wall times depend on the host, so independently created study freezes will have different hashes.

## Experimental record

- [Quantizer calibration and trace screening](calibrate.py) · [calibrated reconstruction levels](results/calibrated.json) · [every screened codec](results/trace_screen.json)
- [Actual wire encoder and decoder](codec.py) · [live state and expert grouping](live.py) · [layer scheduler](layers.py) · [development promotion rules](stages.py)
- [Spatial reference optimization and sender-local estimator](spatial_math.md) · [development oracle data](spatial_results/oracle.json)
- [Controlled temporal experiments](temporal.md) · [temporal derivations and ownership](temporal_math.md) · [fixed-message replay](temporal_results/replay.json)
- [Fresh-item sampling and freeze](confirm.py) · [paired inference](analysis.py) · [verification](verify.py)

Layer-interleaved execution keeps independent hidden streams and residual stores. It runs identical layer calls for each arm while its weights are resident, then advances to the next layer. The native and two-bit CR parity test compares every vocabulary logit and router ID against the original model entry point. Per-arm forward times count active execution with shared resident weights. They depend on scheduling and the CPU filesystem cache.

Additional registered transfer is reproduced with the following commands after the freeze. PG-19 uses a pinned test file list and the public DeepMind book objects. The report records the exact downloaded hashes. ARC-Challenge uses the v1 answer-letter prompt on fresh questions. [PG-19 benchmark](https://github.com/google-deepmind/pg19) · [ARC benchmark](https://huggingface.co/datasets/allenai/ai2_arc)

```sh
"$PY" phase3/extra.py evaluate
"$PY" phase3/extra.py analyze
"$PY" phase3/dev_tables.py
"$PY" phase3/registry.py
```

The optional [September checkpoint transfer](transfer.md) uses an additional local BF16 cache. The [resource measurements](efficiency.md) include isolated encoder, decoder, sender reconstruction, compact Echo and transient workspace benchmarks.

## Wire and information boundaries

The header uses 16 little-endian bytes for token, sender, home, layer, bits, log-group, scale width, vector width and flags. Ranks install the packet format, codebook, transform sign seed and layer schedule out of band. Raw value codes follow in least-significant-bit-first order; numeric parameters follow in group order. A positive Hadamard size applies a shared reproducible sign vector before the orthonormal transform; a negative size applies the unsigned transform. The decoder reverses the operations. Every decoder receives a byte array. A compensated sender can run the same decoder locally before updating its state. The simulator shares the deterministic reconstructed tensor and gives the cost of duplicating that work in the resource benchmark. An encoder has access to its own group and local residual only. Local and reconstructed groups join at the receiver in FP32 before conversion to the model's BF16 residual path. The model always computes subsequent routers on this perturbed stream.

The frozen v1 two-bit packet uses 512 bytes of values, 256 of parameters and 16 of header. A 2-bit scalar codebook with one FP16 scale per 32 values costs 656 bytes in total. It stores its four reconstruction levels once per deployment, 16 FP32 bytes, and requires no per-message book ID under the shared job configuration. A 3-bit codebook with groups of 32 costs 912 bytes. Grouped BF16 costs 4,112 bytes per remote return. Local groups bypass the wire. Per-target traffic includes the final input position's forward pass and excludes right padding. The flattened batch position modulo rank count determines token home throughout each forward.

The [restorable baseline archive](baseline.zip) has 253 verified members, covering the complete original workspace. Run `python3 phase3/archive.py` to recheck it. The [independent split audit](results/split_audit.json) verifies each WikiText token span against raw text offsets and checks LAMBADA and ARC scored-token uniqueness. Run `"$PY" phase3/split_audit.py` once the confirmation input manifests exist. The [implementation review](REVIEW.md) describes the separate dispatcher, parity, scorer and provenance checks.

The delivered run verified 144 frozen confirmation batch-arm files. The [source and result checksums](source_results.sha256.json) bind the delivered artifacts. To reproduce the readable tables and development figure, run `"$PY" phase3/tables.py` and `"$PY" phase3/dev_plot.py` after their CSV inputs have been created. [Core quality and communication frontier](results/pareto.png) · [Development frontier](results/dev_pareto.png)
