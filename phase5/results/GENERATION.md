# Generation stability and task checks

[F] For each architecture two fresh articles supplied a 24-token prefix. Each arm greedily generated six tokens, fed back its own choices and reset its per-forward histories. These tiny paired trajectories diagnose implementation sensitivity. A changed token alters all later conditioning. The tests have limited power to assess generation quality or equivalence.

## OLMoE

| Metal candidate | Matches own CPU /12 | Common prefix /6 per prompt | Matches native /12 | Native prefix /6 per prompt |
|---|---|---|---|---|
| Grouped BF16 | 12 | [6, 6] | 12 | [6, 6] |
| Rotated ordinary 2-bit | 0 | [0, 0] | 1 | [1, 0] |
| Rotated dual history (Echo adaptation) | 6 | [0, 6] | 0 | [0, 0] |
| Shared32 stateless | 1 | [1, 0] | 6 | [6, 0] |
| Phase 4 shared32 + single EMA | 1 | [0, 0] | 1 | [1, 0] |
| 3-bit + CR | 0 | [0, 0] | 1 | [1, 0] |

## Granite

| Metal candidate | Matches own CPU /12 | Common prefix /6 per prompt | Matches native /12 | Native prefix /6 per prompt |
|---|---|---|---|---|
| Grouped BF16 | 12 | [6, 6] | 12 | [6, 6] |
| Rotated ordinary 2-bit | 0 | [0, 0] | 0 | [0, 0] |
| Rotated dual history (Echo adaptation) | 2 | [0, 2] | 8 | [6, 2] |
| Shared32 stateless | 11 | [6, 2] | 11 | [6, 2] |
| Phase 4 shared32 + single EMA | 3 | [0, 3] | 3 | [0, 3] |
| 3-bit + CR | 6 | [6, 0] | 8 | [6, 2] |

## OLMoE ARC-Challenge

[E] This diagnostic reuses the first 32 questions and the frozen prompt and answer-letter scoring rule. It compares implementation behavior on an archived reasoning panel. The 95% paired intervals resample questions and are unadjusted.

| Candidate | Correct /32 | Mean choice NLL | Accuracy difference vs rotated ordinary | Paired 95% |
|---|---|---|---|---|
| Native BF16 | 24 | 0.797 | 0.062 | [0.000, 0.156] |
| Grouped BF16 | 24 | 0.799 | 0.062 | [0.000, 0.156] |
| Rotated ordinary 2-bit | 22 | 0.829 | 0.000 | [0.000, 0.000] |
| Rotated dual history (Echo adaptation) | 21 | 0.904 | -0.031 | [-0.156, 0.062] |
| Phase 4 shared32 + single EMA | 23 | 0.851 | 0.031 | [-0.062, 0.125] |
| 3-bit + CR | 21 | 0.877 | -0.031 | [-0.156, 0.062] |
| INT8 predictor weights, stateless | 20 | 0.946 | -0.062 | [-0.219, 0.094] |

[F] Counts include every planned prompt and choice test. The distributed CPU harness additionally exercises KV-cached decoding. [OLMoE token sequences](hybrid/olmoe/greedy.json) · [Granite token sequences](hybrid/granite/greedy.json) · [Per-question choice records](arc) · [Distributed entry point](../dist/inference.py)
