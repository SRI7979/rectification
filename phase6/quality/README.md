# Quality at higher return rates

[F] The Phase 6 study reuses the sealed Phase 3/4 physical CPU packet codec, the two independent dispatch-endpoint predictors and the Phase 5 layer-major scheduler. Each arm owns a separate evolving activation, router trace and forward-local history. Frozen BF16 model weights stay on CPU. The scheduler keeps layer parameters warm across arms and was previously checked against the normal Hugging Face entry point. Sixteen OLMoE or twenty-four Granite layers run per forward. Granite uses its own tokenizer on the identical source text. The fresh articles are unseen by prior project experiments. WikiText source text can overlap the checkpoints’ pretraining corpora.

[F] Historical return families have separate byte budgets. On OLMoE, the wide signed symmetric three-bit format costs 800 bytes and the Phase 3 rotated fitted three-bit format costs 912. The finer fitted group-32 three-bit and four-bit formats cost 1,040 and 1,296 bytes. The corresponding Granite packets cost 408, 464, 528 and 656 bytes. These counts include the 16-byte record header, all packed channel codes and either one FP16 scale or both an FP16 slope and offset per group. The CPU records have consecutive compact rows, with no additional collective pitch. Physical transport may have its own padding and count exchange. [Prespecified test](PROTOCOL.md) · [Additional historical control](HISTORICAL_CONTROL.md) · [Byte and quality results](REPORT.md)

## Reproduction

[F] Use the Python environment and public model/data caches described in the Phase 5 reproduction guide. The code reads existing BF16 model and predictor weights. No calibration uses confirmation articles. In an isolated copy with a fresh phase6/quality/results directory, run the following commands. Development rounds for a model use the same complete 12-document batch. Confirmation uses fixed batches of eight to reproduce the original grouping and floating-point kernel shapes. Each padded row length is a multiple of eight, so the virtual home of a valid token equals its within-window position modulo eight. A different batch shape can still change numerical outputs.

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false GRANITE_THREADS=2 OMP_NUM_THREADS=2
export PATH="$HOME/Library/Caches/errorledger-env/bin:$PATH"
for m in olmoe granite; do
    threads=2
    if [ "$m" = granite ]; then threads=1; fi
    python -B phase6/quality/run_quality.py "$m" dev --threads "$threads"
    python -B phase6/quality/run_quality.py "$m" dev --round 2 --threads "$threads"
    python -B phase6/quality/historical_control.py "$m" dev --threads "$threads"
done
python -B phase6/quality/plan_quality.py freeze
python -B phase6/quality/plan_quality.py sample
for m in olmoe granite; do
    python -B phase6/quality/historical_control.py "$m" confirmation
done
python -B phase6/quality/results_quality.py
python -B phase6/quality/audit_quality.py
```

[F] To resume interrupted confirmation in two disjoint fixed shards, run `python -B phase6/quality/resume.py`. It checks existing article IDs, arm configurations and input and scorer hashes, runs OLMoE before Granite, then rebuilds and audits the final analysis. The scorer atomically replaces each new arm record. A local process lock prevents simultaneous supervisors. `python -B phase6/quality/checkpoints.py` independently reads the cached model shards and tokenizer files and verifies their hashes against the sealed project records. [Cache verification](results/checkpoints.json)

[E] All 208 fresh windows were unique at the 32-token level. Across 858 archived pilot, development, calibration and evaluation windows, zero shared a contiguous sequence of 32 OLMoE tokens with a fresh window. This input-only check used the frozen sample and added no exclusions. Reproduce with `python -B phase6/quality/overlap_audit.py`. The sample covers 208 of 313 eligible WikiText titles, with one window per title. Generalization to other domains and overlap with model pretraining remain open. [Lexical overlap audit](results/overlap_audit.json)

[F] Corpus perplexity exponentiates total shifted next-token NLL divided by the number of scored targets. Logit RMSE averages squared deviations across the vocabulary at those scored positions, then takes the square root. A routing change counts a top-eight expert set that differs from native at one nonpadding input position in one layer, including the final input position. The byte denominator is the number of scored targets, while dispatch and return counts include every nonpadding input position. Granite retokenizes the source windows, so interpret each perplexity relative to that model's native reference.

[F] Independent confirmation batches can be assigned by --start and exclusive --end, with identical batch indices and finalized manifests. Repeated completed batches check source and input hashes. The scorer saves article-level NLL sums, counts, logits SSE/denominator, router-set disagreement, measured packed bytes, paired ledger traffic, state footprint and predictor endpoint discrepancy. Hot-path timings from this CPU study have no systems interpretation. The frozen primary is tested at the originally registered family-wise level. A separate prespecified four-endpoint family tests one three-bit and one four-bit arm per model with Bonferroni-adjusted upper bounds. Screening and all other nominal comparisons are exploratory. [Secondary rate tests](RATE_SECONDARIES.md) [Absolute and paired statistics](results_quality.py) · [Independent checks](audit_quality.py)
