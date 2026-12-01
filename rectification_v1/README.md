# Every Bit Counts

Rectification v1 tests Causal Rectification inside the pretrained OLMoE-1B-7B-0125 base model. The [protocol](protocol.md) specifies development, configuration selection, the freeze and statistical analysis. The [study report](FINDINGS.md) interprets the measurements. The [independent audit](AUDIT.md) and [development results](DEVELOPMENT.md) document the evidence available before held-out scoring.

## Forward computation

Each token has a fixed home rank. Sixty-four experts occupy contiguous blocks across eight virtual sending ranks. The 32-rank development intervention changes the placement. At each layer the model computes its actual top-eight gates and experts from the current hidden state. Each sender sums gate-weighted BF16 expert output in FP32 and rounds its vector to BF16. Local groups bypass transmission. Remote codes are reconstructed to FP32, combined with local groups and returned to the original residual connection in BF16. Every independent forward initializes fresh state. An inactive token–sender pair retains its state until a revisit. All eight source ranks and every token in a batch have distinct keys. The runner reuses the pilot's audited model loader and expert dispatch. [Pinned model](https://huggingface.co/allenai/OLMoE-1B-7B-0125/tree/9b0c1aa87e34a20052389dce1f0cf01da783f654) · [Upstream dispatch](https://github.com/huggingface/transformers/blob/v4.48.1/src/transformers/models/olmoe/modeling_olmoe.py)

For a remote vector y and stored error r, Causal Rectification encodes u = y + αr and stores u − Q(u) after decoding. The next read sees the selected storage precision. A zero gain gives ordinary communication. The mechanism experiment stops low-bit coding after the specified prefix and uses grouped BF16 for the remaining layers. Later routers always execute on the resulting hidden states.

## Echo comparator

The published Echo all-reduce maintains two exponential averages and uses the blended update before quantization. We use its reported decay constants .7 and .3, weight .35 on the slower average, and test gains .75 and 1 on development. For sparse expert returns, a sender can reconstruct the value it sent. We update its two averages with the sender-local residual u − Q(u) each time that token revisits it. Echo's original distributed residual uses a rank's compensated input and a share of the all-reduce output. Our communication pattern, feedback observation and update cadence form an adaptation. The comparison includes both a shared symmetric codec and a zero-aware affine option with two half-precision parameters per group. The affine option anchors mixed-sign groups on zero and one-sided groups at their minimum. These are CPU numerical experiments on the expert return leg. [Echo, sections 4–5 and table 8](https://arxiv.org/html/2610.14277v1)

## Storage and byte accounting

FP32 allocates H channels for every token and rank, including the unused local slot, as in the pilot. Compact BF16 and INT8 omit that slot with a direct index mapping. INT8 stores signed residual codes plus one FP16 scale per 64 channels. Sparse BF16 holds sorted int32 pair keys and BF16 rows for visited remote pairs. Updating sparse rows can allocate a new merged table. Reported persistent bytes include every state tensor and sparse key or scale. Temporary tensors, framework allocations, diagnostics and allocated padding are distinct from useful residual values. Reported peak state bytes include the padded batch footprint. The host timer covers state reads and writes, including sparse reconciliation, and excludes the initial dense allocation.

The wire model specifies a 16-byte little-endian header on **every** remote vector. It contains token ID, sender, home, layer, precision, log2 group width, numeric parameter size, hidden width and format flags. Values use ideal packed integer codes. Symmetric coding adds one scale per group, affine coding adds a scale and zero point, and one-bit coding sends signs with a mean-absolute-magnitude scale. Both parameters are rounded to their transmitted precision before reconstruction. A BF16 message includes the same header. All evaluated widths divide 2,048 exactly, with no padding in the packet. For example, a 4-bit symmetric, 32-channel FP16-scale message uses 1,024 value bytes, 128 scale bytes and 16 header bytes. The byte counts cover an explicitly specified return-message format. Dispatch, link-level framing, runtime scheduling and device transport remain outside the experiment. The unit tests independently bit-pack representative packets and check the lengths. [Codecs and residual stores](method.py)

## Reproduction

Run from the repository root using the pilot's Python 3.12 environment and requirements. The M4 run uses four CPU threads. The existing model cache at `~/Library/Caches/errorledger-olmoe` is reusable. On another machine, initialize a cache with the pilot's `olmoe/prepare.py`. Development downloads the WikiText validation file. Additional public test files are fetched only after the freeze.

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
PY="$HOME/Library/Caches/errorledger-env/bin/python"
CACHE="$HOME/Library/Caches/errorledger-olmoe"
RUN="rectification-repeat"
"$PY" rectification_v1/test_method.py
"$PY" rectification_v1/test_validity.py
"$PY" rectification_v1/audit.py "$CACHE" pilot-audit-repeat.json
"$PY" rectification_v1/study.py dev --cache "$CACHE" --out "$RUN"
"$PY" rectification_v1/study.py freeze --cache "$CACHE" --out "$RUN"
"$PY" rectification_v1/study.py test --cache "$CACHE" --out "$RUN"
"$PY" rectification_v1/analyze.py "$RUN"
"$PY" rectification_v1/tables.py "$RUN"
"$PY" rectification_v1/plot.py "$RUN"
"$PY" rectification_v1/verify.py "$RUN"
"$PY" rectification_v1/check_split.py "$CACHE" "$RUN"
```

Each batch result contains per-item scores, per-layer diagnostics, elapsed time and actual persistent state size. The development manifest binds the source and protocol. The freeze binds the selected arms and development files by SHA-256. The test stage verifies those hashes before scoring. The [complete summary](results/summary.csv), [paired intervals](results/paired.csv), [layer diagnostics](results/mechanism.csv) and [held-out tables](results/TABLES.md) are generated from the per-item batch files. Input manifests record pinned dataset revisions, file hashes, example IDs, article clusters and exact input token IDs. To audit the pilot archive, run `shasum -a 256 -c pilot-archive.sha256` from this directory. [Immutable pilot manifest](pilot.sha256.json)

## Metrics

Passage perplexity uses the exponential of summed FP64 shifted negative log-likelihood divided by the number of targets. Full-vocabulary logit RMSE and next-token accuracy use the same positions. Route-set changes compare all valid input positions in all layers with native BF16 on the same batch. Padded positions contribute to neither scoring nor traffic. LAMBADA final-word accuracy requires all target subwords to be the greedy predictions on the gold prefix. ARC-Easy uses a zero-shot letter prompt and selects the largest logit among valid answer letters. ARC passage metrics describe prompt text, while question accuracy and answer-choice NLL describe task performance. Both extra benchmarks use deterministic samples. [LAMBADA](https://arxiv.org/abs/1606.06031) · [AI2 Reasoning Challenge](https://arxiv.org/abs/1803.05457)

Paired intervals resample whole WikiText articles or whole benchmark items and recompute the aggregate metric on each draw. This keeps the two windows per WikiText article together. The primary unit is nats per next-token target. Negative loss differences favor the first named arm. Depth correlations are exploratory rank associations across examples, with the same final loss comparison reused across layers.
