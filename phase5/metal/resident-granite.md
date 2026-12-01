# Granite with a resident MPS model

[F] This supplementary single-device harness places every Granite weight and buffer on the Apple GPU. Native attention, routing, expert linear layers and KV caching run through Transformers and PyTorch MPS. The custom return codec uses the existing Metal command queue. It stages BF16 gate-weighted vectors, routing metadata and predictive inputs through CPU memory. The reconstructed BF16 MoE output returns to MPS for the next live layer. The native router also exposes the per-expert segment sizes to the host. The results count each explicit interface separately. Unified-memory copy counts describe program traffic and cannot directly determine physical DRAM traffic.

[E] The operator check exercises an intentionally small random one-layer model at the real 1,024-channel width. It runs prefill and two incremental decode steps. It checks the native instrumented path, ordinary rotated coding, grouped BF16 and frozen predictive single-history coding. It compares every Metal codec against a CPU return implementation with the same MPS model body. Tiny-model outputs are an engineering check. [Probe results](resident-granite-probe.json)

[F] The pretrained run verifies the probe's implementation hashes, loads the previously pinned BF16 Granite checkpoint, and uses the first two Phase 4 development texts with one fixed-length request at a time. The default workload uses twelve prompt tokens, three generated tokens, two warmups and seven samples per candidate and prompt. Independent forwards reset ledgers. Teacher-forced NLL, logit and route errors, generated IDs, synchronized TTFT and ITL, aggregate codec device time, explicit staging, serialized returns and sampled allocated memory are recorded. A failed native/no-codec or MPS-body grouped comparison stops the timing run and saves the observed failure. The report also retains any runtime MPS operator error. Other jobs should release their models before a full-checkpoint run on a 16 GiB system.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
export GRANITE_THREADS=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python phase5/metal/resident_granite.py probe
python phase5/metal/resident_granite.py run --output phase5/metal/resident-granite-run.json
```

[F] These metrics apply to a single Apple GPU using explicit host staging. The two-rank Gloo and remote NCCL tests use separate processes and transport protocols. The full pretrained run passed. [Synchronized request measurements](../results/RESIDENT.md) · [Raw samples and residency evidence](resident-granite-run.json)
