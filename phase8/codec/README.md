# Phase 8 live scoring and packet audit

[F] Each arm runs the complete frozen BF16 model. Eight contiguous virtual owners process their selected experts. A local expert reads the native BF16 token activation. A remote expert reads its decoded dispatch message. Within each owner the expert gate multiplication uses BF16, the weighted contributions are accumulated in FP32, and the owner vector is rounded once to BF16. After return decoding, the home sums owners in FP32 and casts to BF16 for the subsequent native model layers. Each arm computes its own later attention, hidden states, gates, and top-eight expert routes. No packet crosses a physical device link in this experiment.

[F] For token t, remote owner s and layer l let y denote that owner's rounded contribution. A predictive endpoint computes p from identical locally available dispatch fields and the immutable predictor weights. On a feedback layer the sender codes u = y − p + 0.75 L[t,s]. The receiver adds p to the decoded q. The sender stores the innovation u − q in the pre-existing dense q8 store of seven remote owners per token. At an ordinary layer p and the feedback contribution are zero. Each arm creates fresh state for each independent forward. The wire key combines the flattened (padded) batch token index with its sender. Keys cannot move between tokens. The implementation checks exact equality of independently computed endpoint predictions. A local contribution bypasses both codecs. These equalities describe packet arithmetic and do not bound end-to-end model error.

## Application wire accounting

[F] Each remote token/owner pair generates one dispatch and one return. The header of each leg uses 16 bytes. The dispatch includes an ordered 8-bit global expert ID and raw BF16 gate (three bytes total) for each expert owned by its destination. Returns have no repeated routing slots. The packet quantities below are per vector of width H. All supported H are multiples of 128. Values occupy contiguous bytes, with the first four-bit code in the low nibble. No transport or synchronization overhead below the application packet is modeled.

| Per-vector representation | Code bytes | Additional bytes | Exact assumptions |
|---|---:|---:|---|
| BF16 | 2H | 0 | Raw little-endian BF16 |
| FP8 | H | 2H/128 | E4M3FN values, FP16 maximum-based group-128 scales |
| NVFP4-style | H/2 | H/16 + 4 | E2M1 with E4M3FN group-16 scales and one FP32 normalizer per row |
| MXFP4-style | H/2 | H/32 | E2M1 with unsigned exponent-biased E8M0 group-32 scales |
| Signed INT4 | H/2 | 2H/32 | Symmetric −7…7 two’s-complement, FP16 max/7 per 32 features |
| Historical fitted four-bit return | H/2 | 4H/64 | Affine group-64 fit, FP16 slope and intercept |
| Historical rotated three-bit return | 3H/8 | 4H/64 | Signed Hadamard-128 transform and group-64 FP16 affine parameters |

[F] NVFP4-style uses row normalizer max(abs(x))/(6×448), default 1 on an all-zero row. Each block stores the nearest E4M3FN representation of (block max/6)/normalizer. MXFP4-style stores scale 2 raised to floor(log2(block max))−2 for positive block max, clamped to exponents [−127,127]. An all-zero MX block stores exponent zero. Both formats choose the nearest of 0, 0.5, 1, 1.5, 2, 3, 4, 6 by magnitude, round ties toward an even low mantissa bit, and add the sign bit. These are specified software reference codecs for communication. Vendor hardware kernels, GEMM layouts, tensor-global scaling, stochastic rounding and swizzling can differ. New format IDs are 3 (NV), 4 (MX) and 5 (INT). Return flag 1 and zero routing slots distinguish the return direction.

## Run and audit

[F] Use the pinned local Python environment with the frozen weights installed. The phase reproduction entry point supplies checksummed inputs and stage releases. A release binds the precise scorer source hashes, per-model method and panel files. Results commit atomically by batch. The scorers refuse a different restoration identity. The development stage permits precisely the twelve historical development articles. Outputs carry document IDs, separate legs, exact expert-slot charge, model metrics, per-layer mechanism measurements, and the peak reported feedback storage in bytes for that batch. Each row repeats that batch-wide peak. Averaging peaks over tokens or summing across rows overcounts memory. Token and route counts exclude padding. Routes and communication include the last input position. NLL, accuracy and logit error include next-token predictions only.

```sh
py="$HOME/Library/Caches/errorledger-env/bin/python"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
"$py" -B phase8/codec/audit.py
/usr/bin/caffeinate -i "$py" -B phase8/codec/audit.py --checkpoints
"$py" -B phase8/codec/run.py --prepare-development
/usr/bin/caffeinate -i "$py" -B phase8/codec/run.py --stage dev --model olmoe \
  --docs phase8/codec/dev/articles.json --methods phase8/codec/dev/olmoe-baselines.json \
  --batch-size 4 --output phase8/codec/results/baselines/olmoe \
  --captures phase8/codec/results/captures/olmoe
```

[F] The independent scalar oracle constructs complete code and scale byte strings and decodes representable values without the implementation’s vectorized E2M1/E4M3 quantizers. It checks group boundaries, zero blocks, near-zero scales, signed zero, nearest-even midpoints, saturation, packet reordering, malicious headers and truncation. The packed reference checks reside in [audit.py](audit.py) and [checks/wires.json](checks/wires.json). Dev control checks compare four live arms to the historical grouped-reference development fixture and two arms to the earlier native-reference development fixture on absolute endpoints. The original native BF16 and grouped BF16 differ by accumulation order. The fresh logit/routing comparator is explicitly grouped BF16. See [scorer](live.py), [wire implementation](packets.py) and [run and freeze checks](run.py).

## Fixed-step entropy extension

[F] A fixed-step layer produces a clipped signed four-bit code and serializes the indices with the per-layer fitted rANS table. The sender concatenates genuine variable-length records. The home decoder parses that byte array, verifies record lengths and headers, and reconstructs the residual from the fixed step. The scoring hook records each individual emitted extent against its article. It additionally charges the table and step (36 bytes per directed link on 56 links) per entropy layer per forward. The setup charge is split over articles in the batch, with any integer remainder allocated to the earliest row. The published single-article robustness and batched development/confirmation measurements therefore have different table amortization. [Physical fixed-step codec](../schedules/fixed.py) · [Entropy design](../schedules/PROTOCOL.md)

[F] The mandatory baseline run predates the entropy extension. Its exact three scorer source files are archived in [stage1_sources](stage1_sources). Candidate records bind the extended scorer and all involved rANS source/table files. A fresh confirmation release binds the model-specific scorer and inputs before any fresh article forward. [Mandatory baseline measurements](BASELINES.md)

[F] The compact development captures store one deterministic remote packet at each layer for each article. Both FP8-dispatch arms record the encoder input u, independent predictor p, home and decoded activations, IDs and gates, encoded return bytes, and the flattened token/owner key. Their per-batch hashes are in the baseline records. [Archived captures](results/captures)

[F] A separate deterministic audit compares chunked long-context logits and unordered route-set metrics against the full reference on up to 2,047 next-token targets. It also exhaustively maps all 224 remote keys of a 32-position, eight-owner forward to distinct q8 ledger rows, writes alternate keys in reverse order, and checks untouched keys and an independent forward store. Run the audit with `audit.py --metrics`. [Metric and ledger checks](checks/metrics.json)
