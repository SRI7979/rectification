# WP0 · Power and prospective tests

[F] **WP0 passed.** Frozen SHA-256 `9793de556ef8f88f6c6b60ca7c98e6827e16d7f3d38fd779b3223051602b29d6` binds the WP1 scorer, analysis, fixed WP3 integer contract, WP4 hypothesis, article order and Phase 6 seal. At lock time both confirmation output directories contained zero scored batches. The primary question is whether a compensated complete communication protocol can meet quality, traffic and same-budget ordinary-comparator criteria on both pretrained models. [Registered tests](PROTOCOL.md) · [Freeze](freeze.json)

| Model | Rate | Planning NLL SD (nat/target) | Planned article maximum | Predicted one-model NI power at true zero excess | At true +0.0025 nat |
|---|---:|---:|---:|---:|---:|
| OLMoE | 4 | 0.02658 | 488 | 95.0% | 33.4% |
| OLMoE | 3 | 0.05836 | 2,352 | 95.0% | 33.3% |
| Granite | 4 | 0.05850 | 2,360 | 95.0% | 33.3% |
| Granite | 3 | 0.09270 | 5,928 | 95.0% | 33.3% |

[D] The 0.5% relative PPL margin is exactly log(1.005)=0.00498754 nat/target. Planning targets 90% power per model under equality, then adds a 20% reserve. The model-specific means in the table assume the historical dispersion, a normal approximation, and each rate's fixed sample maximum. They do not include the effect of stopping for futility, the additional percentile-bootstrap requirement, the traffic test, superiority to ordinary, or dependence between architectures. Resolving very small positive gaps near the margin would require more information. [Inputs, power and sensitivity](power.json) · [Power calculation](power.py)

[E] On OLMoE the variance proxy uses 48 exact shared Phase 6 articles. Eight Granite development articles had matching native loss and target counts across earlier scorers. Four had different tokenization lengths. The Granite size also incorporates a conservative dispersion proxy from the full previous 96-article rate panel against native and the separate 12-article FP8-to-native comparison. The historical fitted four-bit quantizer used group 32; Phase 7 group 64 changes the codec. These are design proxies. WP3's prior OLMoE floating-precision intervention had SD 0.0740 on 12 development articles. With N=2,360, the 80%-power SD threshold for its +0.003 nat margin, assuming zero excess, is 0.0520. A successful systems gate would therefore still leave appreciable model-quality uncertainty. [Matched contrasts and historical file hashes](power.json)

[F] The three allocations each contain 5,928 unique WikiText-103 train titles and one source window per title. Every WikiText-2 train/validation/test title is excluded. Across 27,896 eligible titles, 28 candidate windows failed the preregistered screening for overlap or insufficient token length. No selected OLMoE window shares an exact 32-token span with another selected article or an archived project window. Granite consumes a fresh tokenization of the same text. Local WP1 uses model/rate-specific prefixes from the first allocation. Conditional DeepSeek and WP4 evaluations use exclusive title allocations. [Disjointness and integrity audit](audit.json) · [Pinned inputs and allocation recipe](sample.py)

[F] Release the first 64 articles per model for all ten arms. At subsequent predeclared looks, remove a contender only under the fixed rule and retain each control needed by a surviving arm. Complete-data decisions on efficacy require both architecture endpoints at their prespecified N. If the protocol stops early, report the reason, common first-look comparison and last observation count for each arm. A stopped arm cannot establish equivalence or rule out effects across other datasets. No optional efficacy or hardware performance claim is supported by this preregistration.

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
PY="$HOME/Library/Caches/errorledger-env/bin/python"
"$PY" -B phase7/design/power.py
"$PY" -B phase7/design/sample.py --fetch
"$PY" -B phase7/design/freeze.py
"$PY" -B phase7/design/audit.py
# After the first 8 eight-article batches finish on both architectures
"$PY" -B phase7/design/infer.py --n 64 --record
```

[F] An independent verifier reconstructs the chain of **completed** authorized looks from the immutable scorer batches. It recomputes article pairing, target totals, byte ratios, ratios of sums, standard errors, fixed-N bootstrap and Student bounds, futility, remaining controls and the final winner. Run `"$PY" -B phase7/design/attest.py --record` after each released decision. [Independent reconstruction](attest.py)

[F] Before the first combined WP1 look, an append-only WP4 supplement registered a second, fixed-sequence method for offline per-layer scheduling. A 10% development return-SSE reduction enables the predictor. Across all archived development layers, OLMoE enables 14/16 at four bits and 8/16 at three. Granite enables 18/24 and 6/24, respectively. The calibration used 96 original token positions (eight per historical development article) per layer and all remote returns on those positions. This establishes which layers the specified rule selects. Timing and quality require separate gated evaluations. [Timestamped supplement](wp4_supplement.json) · [Exact policy and hypotheses](WP4_SCHEDULE.md) · [Masks and SSE totals](development_masks.json) · [M4 timing runner](schedule_timing.py)

[F] OLMoE's route-only coefficients are present in the Phase 6 archive. Granite has archived mean and shared32 factors, but its 24 route-only coefficient sets were never fitted in Phase 6. An eligible Granite primary would first require the identical Phase 6 route-only weighted-regression recipe on the separate historical Granite fit captures and a hash of its coefficients before WP4 article scoring. The sparse scheduling calibration uses the already archived shared32 factors on both models. [Original coefficient fit](../../phase6/sideinfo/routefit.py)

[F] A separate tokenizer check reproduced every stored Granite ID across all 17,784 excerpts. OLMoE consumes the 64 IDs sliced from the full article. Isolated re-tokenization can choose a different segmentation even when those IDs decode to the same excerpt. Across the three allocations there are seven windows whose OLMoE decoding introduces a replacement character at a truncated UTF-8 boundary. The local panel's two such windows are at zero-based positions 1,191 and 4,766, beyond the OLMoE four-bit maximum; three-bit retired at 64. All protocols on a given model receive identical frozen IDs. [Full boundary audit](tokenization_audit.json)

[F] The excerpt text comes from Wikipedia contributors via the WikiText corpus of Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher. The three manifests provide each excerpt's normalized source article title and selection offset. The corpus card describes Creative Commons Attribution–ShareAlike licensing. Its structured metadata lists CC BY-SA 3.0 and GFDL, while its licensing section links CC BY-SA 4.0. The pinned card retains both publisher statements. [WikiText dataset card](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/README.md) · [Original dataset paper](https://arxiv.org/abs/1609.07843)

## Released WP1 decision

[E] Four complete, independently reconstructed looks at 64, 128, 256 and 488 articles ended in **FAIL**. At its fixed N=488, OLMoE's four-bit stateless predictor had ΔNLL +0.006515 versus joint FP8, with one-sided t and bootstrap upper bounds +0.009880 and +0.009941. Prediction plus feedback had ΔNLL +0.004614, with upper bounds +0.007815 and +0.007777. The latter point estimate lies within the +0.004988 margin; the required bounds exceed it. Both finalists used 77.89% of joint FP8's accounted bytes. Their paired NLL differences from ordinary four-bit were −0.01749 and −0.01939, with both preregistered OLMoE upper bounds below zero for each method. Granite's 488-article results are interim measurements; the cross-model rule closed collection before its fixed N. This distinguishes improvement over same-rate ordinary compression from evidence for the specified joint-FP8 frontier. WP4's two methods remain untested on fresh titles. [Terminal decision](looks/look00488.json) · [Independent audit, all four looks](attestations/through00488.json) · [Frozen development mask commitment](wp4_masks_lock.json)

[E] At the fixed OLMoE four-bit endpoint, the observed article-influence SD was 0.02965 nat for stateless prediction and 0.02821 for prediction plus feedback, versus the planning proxy of 0.02658. Their one-sided t intervals added 0.003365 and 0.003202 nat to their point estimates. The latter method had only 0.000374 nat of room between its estimate and the margin. These observed widths explain the precision of the actual decision. [Fixed-endpoint estimates and standard errors](looks/look00488.json)
