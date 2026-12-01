# Reproduce Rectification V1.5 Phase 8

The release contains frozen methods, per-article measurements, interval code, calibration factors, CPU packet implementations, Apple Metal timings and a separate vLLM quality-simulation path. From the repository root, install the pinned requirements in a Python 3.12 environment. Then reproduce the two-model decisions from the article records with one command.

```sh
python -B phase8/reproduce.py
```

This command rehashes distributed files and independently rebuilds the official paired estimates, upper bounds and secondary metrics from complete article records. In the original research workspace it also rechecks all predecessor seals. It compares all derived values to the immutable results. The explicit audit in `phase8/audit_stats.py` uses a second implementation of the ratio, t bound and bootstrap. See `phase8/REPORT.md`, `phase8/paper/AUDIT_GUIDE.md` and `phase8/paper/AI_USE.md`.

## Full model replay

Both models require their pinned CPU BF16 checkpoint and tokenizer. On the original Mac they are already cached in `~/Library/Caches/errorledger-olmoe` and `~/Library/Caches/rectification-granite-1b`. On another machine, prepare those paths with `python phase8/open/fetch.py olmoe` and `python phase8/open/fetch.py granite` after installing the dependencies. This downloads public checkpoints and verifies the exact converted shard bytes. Weights are omitted from the source release.

```sh
python -B phase8/reproduce.py rescore --out /path/outside/the/repository/phase8-replay
```

This replays every registered fresh and robustness forward on its own model and compares the resulting per-article values, before reproducing the decisions. It runs locally. Exact replay uses the recorded Torch model implementation, BF16 arithmetic, batches of eight for confirmation, single-article robustness and the pinned runtime. Cross-platform reductions can yield small differences. Use a separate empty output directory to start a new computation. A partial output from the same frozen experiment can resume. A Mac supervisor wraps long CPU jobs in `caffeinate -i`. Keep the machine connected to power for unattended work.

## Other entry points

- To score your texts, supply a local JSONL file containing unique `id` and `text` fields. Run `python -B phase8/open/evaluate.py --model olmoe --role finalist --texts docs.jsonl --output metrics.json`. Choose `primary`, `ordinary` or `reference` for controls. The evaluator verifies the model cache and recomputes both legs and every downstream router.
- To reproduce baseline and development diagnostics, use the commands and pinned fit/development activation inputs listed in `phase8/codec/README.md` and `phase8/schedules/README.md`. To regenerate the original calibration traces from the same checkpoint and bundled fit/development manifests, run `python -B phase8/open/trace_inputs.py olmoe` and then the same command with `granite`. These commands verify every capture digest. For actual device timing, use the native Apple GPU protocol, sources, physical input traces and frozen schedules in `phase8/metal/`. Device times vary across runs.
- To reconstruct the fresh WikiText allocation from public data, run `python -B phase8/open/allocate.py fetch` and `python -B phase8/open/allocate.py replay`. The release includes a digest index of previously excluded titles and 32-token spans. The allocator verifies the complete bytes of all three output panels.
- For the GPU serving quality simulation, see `phase8/open/vllm/README.md`. The upstream quantize/dequantize hooks and the local packet scorer have different payload boundaries. See `phase8/open/DEFERRED.md` for future independent CUDA and DeepSeek work.
- To rebuild the distributable archive from the full research tree, run `python -B phase8/open/bundle.py /tmp/rectification-v15.zip`. The MIT license covers project-owned software. Dataset excerpts, dependency code, model weights and specifications keep their own terms. See `phase8/open/NOTICE.md`.

The local Git bundle can be cloned with `git clone rectification-v15.bundle Rectification-v15`. The release commit uses a fixed archival timestamp for deterministic packaging. The study's original local decision sequence is documented in its receipts. No remote hosting account is required.
