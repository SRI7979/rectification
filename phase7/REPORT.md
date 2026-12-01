# Rectification · Phase 7

**[E] Prediction improved four-bit quality at matched communication cost. The preregistered comparison against joint FP8 failed.** On 488 fresh OLMoE articles, four-bit prediction plus feedback used **22.1% fewer total packet bytes** than joint FP8. Its excess loss was **+0.00461 nat/token**. Both required upper bounds (+0.00782 t, +0.00778 bootstrap) exceeded the +0.00499 margin. On the same titles the method improved on ordinary four-bit by **0.01939 nat/token**. Stateless prediction also improved on ordinary, by 0.01749 nat/token, and missed joint-FP8 noninferiority. [Preregistration](design/PROTOCOL.md) · [Terminal decision](design/looks/look00488.json) · [Independent attestation](design/attestations/through00488.json)

[E] On Granite the predictive and predictive-plus-feedback paths used about 21.9% fewer bytes than joint FP8. Their losses were +0.00368 and +0.00666 nat above joint FP8 and −0.03002 and −0.02704 below ordinary four-bit. These are paired estimates at 488 articles. Granite’s fixed endpoint was 2,360 articles; the cross-architecture rule stopped it after OLMoE. Adding feedback to stateless prediction gave −0.00190 [−0.00467, +0.00081] nat on OLMoE and +0.00298 [−0.00067, +0.00663] on Granite. Both pointwise paired intervals span zero. [Terminal and common-sample results](frontier/REPORT.md) · [Five finalists and controls at 488](frontier/FINALISTS.md)

![Preregistered protocols, common first 64 articles on each model](frontier/results/frontier.png)

[F] The two-bit pilot and Phases 1–6 remain intact. The local M4 ran pinned BF16 OLMoE and Granite with live routing, physically serialized packets and eight virtual owners. Every byte figure includes dispatch and return. The 4-bit group size was chosen before new evaluations so the complete protocol could meet the 20% byte target. Source hashes, model weights, fit inputs, panels and statistical tests are independently verifiable. Full decision logs cover 64, 128, 256 and 488 titles. [Design and power](design/REPORT.md) · [Execution environment](environment.json) · [Reproduction instructions](REPRODUCE.md)

## What the experiments support

- [E] The new four-lane sum corrected both inherited CUDA fitter failures on their host-translated fixtures. In the wider screen 26 of 28 architecture–codec pairs passed. Both four-bit finalists passed on both widths. Two Granite three-bit feedback paths still differed at the wire. Physical NVIDIA conformance remains unmeasured. [CUDA correctness](cuda/REPORT.md)
- [D] / [E] An integer rank-space predictor achieved identical CPU/Metal output bits in all 7,017,472 tested comparisons. At 1,024 returns its two-endpoint device times were 3.18× (OLMoE) and 3.30× (Granite) the floating predictor’s times. All six registered latency cells failed. The FP predictor was retained. [Arithmetic, timing and development quality](integer/REPORT.md)
- [E] Receiver-only disagreement of 10% of prediction RMS increased OLMoE loss by +0.16042 nat on 12 development articles. The exact logit decomposition gave −0.09330 linear contribution and +0.25372 KL. The final-layer top-eight set changed at 51.22% of positions. A small, intermittently reused ledger cannot generally correct a receiver discrepancy the sender never observes. [Paired trajectory](mechanism/MISMATCH.md) · [Mechanism and width study](mechanism/REPORT.md)
- [E] The stateless predictor’s benefit fell with increasing bit width in the matched six-arm development experiments on both models. On fresh Granite articles under the registered codecs the gain was larger at four bits than at three, so a fourfold-per-bit rule fails to predict every operating point. [Rate fits and paired intervals](mechanism/REPORT.md)
- [F] The method’s narrow research contribution is a controlled two-endpoint prediction-and-feedback comparison under a complete wire budget. Earlier work already covers EP compensation, activation prediction from references, learned compression and quantization of both legs. [Prior-work audit](references/REPORT.md)

## Decisions

| Work package | Outcome | Evidence |
|---|---|---|
| WP0 · Design | Frozen before fresh scoring. The WP4 scheduling supplement was bound separately before the first joint look. | [Power](design/power.json) · [Freeze](design/freeze.json) · [Supplement](design/wp4_supplement.json) |
| WP1 · Two-model frontier | **FAIL** at OLMoE’s 488-article fixed endpoint. Both finalists met the OLMoE matched-ordinary and byte tests. | [Two model tables and all ten protocols](frontier/REPORT.md) |
| WP2 · DeepSeek | One-command quality run and CPU operator checks prepared. The pretrained third-architecture run was ineligible. | [Runbook and scope](deepseek/REPORT.md) |
| WP3 · Integer predictor | Exactness passed. Latency failed. Fresh quality and folding were gated off. | [WP3 report](integer/REPORT.md) |
| WP4 · Cheaper predictors | Skipped after WP1. The two prospective policies and independent panel are documented. | [Conditional outcomes](conditional/REPORT.md) |
| WP5 · Mechanism | Three-rate fits, a matched-codec development replay, paired layer trajectory and delay analysis. | [Evidence and fits](mechanism/REPORT.md) · [Derivations](mechanism/THEORY.md) |
| WP6 · CUDA arithmetic | 26/28 host-translated cases passed. Both original strict failures were repaired. | [Full correctness matrix and remaining failures](cuda/REPORT.md) |
| WP7 · Physical prefill | Skipped after WP1. No node provisioned, no measured interconnect speedup. | [Scope](conditional/REPORT.md) |
| WP8 · Prior work | 17 primary records and two alternate versions verified. | [Verified bibliography](references/sources.json) |
| WP9 · Paper | Quality, total bytes, mechanism and negative systems results. | [Every Bit Counts](paper/Every_Bit_Counts.md) · [Claims and evidence](paper/claims.md) |

[F] This release closes the tested practical branch over joint FP8 under the user’s registered criterion. It leaves other corpora, context lengths, architectures and physical links uncertain. The outcome supports lower loss than ordinary four-bit at matched bytes. It does not establish identical quality to FP8, a benefit from the ledger alone at four bits, or an end-to-end throughput advantage. [Reproduction](REPRODUCE.md)

[F] The integrated audit independently reconstructed all four registered decisions, the matched comparisons, mechanism fits and hardware records. It reverified 3,109 historical files against the prior manifests. [Release audit](audit.json)
