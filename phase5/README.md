# Every Bit Counts · Phase 5

[F] This directory contains the research code and evidence for GPU implementation, predictive simplification and distributed execution. The complete baseline tree is bound by SHA-256. Phase 1–4 remain the historical reference. [Research report](REPORT.md) · [Results tables](results/TABLES.md) · [Protocol](PROTOCOL.md) · [Frozen systems candidates](results/candidates.json) · [Development decisions](algorithms/freeze.json)

## Evidence and artifacts

| Topic | Evidence |
|---|---|
| Hardware and scope | [Hardware inventory](HARDWARE.md), [raw probe](results/hardware.json) |
| Prediction reliability, compressed weights and selection | [Algorithm study](algorithms/README.md), [fit/development selection](algorithms/freeze.json), [fresh validation articles](inputs/validation.json) |
| Return semantics and real CPU/Metal model paths | [Algorithm and information flow](architecture.md), [Metal sources, testing and timing](metal/README.md), [fused prediction benchmark](metal/fused.md) |
| CUDA source, offline compilation and emulator | [CUDA instructions](cuda/README.md), [strict parity](cuda_results/host_parity.json), [broader sampled traffic](cuda_results/host_stress.json) |
| Isolated ranks, placement, packet accounting and physical GPU runner | [Distributed instructions](dist/README.md), [local sharded serving](results/LOOPBACK.md) |
| GPU latency, quality, memory and frontier | [Numerical tables](results/TABLES.md), [GPU scaling](results/kernel_scaling.png), [fresh quality and cost plot](results/quality_cost.png), [local CPU/Gloo plot](results/loopback_quality_time.png) |
| Generation, ARC and resident Granite | [Greedy and ARC results](results/GENERATION.md), [single-device MPS inference](results/RESIDENT.md), [complete GPU request frontier](results/resident_frontier.png), [device placement and staging](metal/resident-granite.md) |
| Theoretical break-even and its validation | [Performance model](PERFORMANCE_MODEL.md), [all sizes](results/metal_cost.csv), [local interpolation check](results/interpolation.json) |
| Positioning and remaining research | [Primary literature](PRIOR_WORK.md), [negative results](failures.md), [publication requirements](PUBLICATION.md) |
| Provenance and independent checks | [Historical hashes](results/prior.json), [verification results](results/verification.json), [Phase 5 hashes](sha256.json) |

## Reproduce on Apple Silicon

[F] Use the existing local environment or an isolated equivalent. The recorded versions are Python 3.12.14, PyTorch 2.7.1, Transformers 4.48.1, safetensors 0.5.3, NumPy 2.5.5, PyArrow 20.0.0 and Matplotlib 3.10.3. The native wrapper uses the Apple clang++ compiler, Foundation and Metal. The local Gloo tests use the Torch distributed build. No remote compute is necessary for the recorded results. The first four phases document how to validate and populate the public publisher/model and dataset caches. [Prior reproduction instructions](../phase4/README.md) · [Granite artifact preparation](../phase4/granite_prepare.py)

```sh
cd /path/to/Rectification
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export PATH="$HOME/Library/Caches/errorledger-env/bin:$PATH"
python phase5/study.py verify
python phase5/hardware.py
```

[F] For a numerical rerun, use a separate clone or copy. Rebuild measurements in an empty Phase 5 output tree in that copy. File hashes identify the published run. Full-model scores, selected configurations and statistical estimates are reproducible under the recorded environment. Hardware timings and their content digests vary across runs. The freezer deliberately binds code and development observations before generating new article IDs. Do not copy an earlier independently timed run's decision hash onto newly generated outputs.

1. Follow the [algorithm study instructions](algorithms/README.md) to fit, screen, freeze and evaluate. Use the [exact prior-artifact verifier and data sampler](study.py) to seal the historical registry and generate validation *after* the development freeze.
2. Run the [Metal correctness and benchmark commands](metal/README.md) on the actual device. The repository contains the original scalar, tiled and compressed-weight implementation results, component runtimes and real traces. Recompute the gain-zero controls and the local cost-model check with `python phase5/metal/controls.py` and `python phase5/metal/interpolate.py`.
3. Follow the [CUDA reference instructions](cuda/README.md) for host/SM80 checks and the [distributed instructions](dist/README.md) for separate processes, sharded model testing and remote commands. Use only an already-authorized NVIDIA allocation for physical results.
4. Recompute figures and tables after the measured model runs finish.

```sh
python phase5/metal/staged.py olmoe validate
python phase5/metal/staged.py granite validate
python phase5/metal/staged.py olmoe score --start-batch 0 --end-batch 6
python phase5/metal/staged.py granite score --start-batch 0 --end-batch 6
python phase5/metal/greedy.py olmoe
python phase5/metal/greedy.py granite
python phase5/metal/arc.py
python phase5/metal/counts.py
python phase5/metal/allocation.py
python phase5/analysis.py all
python phase5/tables.py
python phase5/loopback_plot.py
python phase5/variant_table.py
python phase5/generation_report.py
PYTORCH_ENABLE_MPS_FALLBACK=0 GRANITE_THREADS=1 OMP_NUM_THREADS=1 python phase5/metal/resident_granite.py probe
PYTORCH_ENABLE_MPS_FALLBACK=0 GRANITE_THREADS=1 OMP_NUM_THREADS=1 python phase5/metal/resident_granite.py run
python phase5/metal/resident_report.py
python phase5/metal/resident_frontier.py
python phase5/verify.py --require-complete
python phase5/study.py verify
```

[F] Rerun the independent verification before using the final evidence. Use `python phase5/seal.py check` to verify every historical and Phase 5 file against the published manifests. For a paper, cite the actual checkpoint, protocol, dataset split and measured execution path. [Audit program](verify.py) · [Deployment validation checklist](PUBLICATION.md)
