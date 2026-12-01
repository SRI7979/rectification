# WP6 · CUDA source correctness

[E] **PARTIAL on the Apple host translation.** The revised ordered reduction passed the complete registered screen on 26/28 arm–architecture pairs. The historical and later development fixtures produced 224 per-layer records spanning 7,308 packet instances and 3,411,968 combined coordinates. Counts include repeated arms and overlapping fixtures. Across recorded rows, the largest decoded relative RMS was 5.35e-05 and the largest history relative RMS was 0.00122. Every arm used the original acceptance bounds, an additional whole-packet byte check, and a reset-and-repeat check. [Full host screen](host.json) · [Independent audit](audit.json)

[E] On the pinned Apple-reference challenge for the two inherited failing codec arms, 0 serialized bytes differed over the 41 OLMoE and 35 Granite pairs at layers 2 and 3. The fixed-operand challenge passed all its checks. Both floating endpoint predictions were already bit-identical in the frozen arrays. The repair changes the fitted quantizer’s per-group FP32 summation order. [Original threshold crossings](diagnosis.json) · [Pinned operands](golden/manifest.json) · [Revised challenge](golden_host.json)

| Compiled return path | OLMoE | Granite |
|---|---:|---:|
| `fit3_ordinary` | pass | pass |
| `fit4_ordinary` | pass | pass |
| `p3_ordinary` | pass | pass |
| `p7_cr3` | pass | fail (1 record) |
| `p7_cr4` | pass | pass |
| `p7_ordinary3` | pass | pass |
| `p7_ordinary4` | pass | pass |
| `p7_pred3` | pass | pass |
| `p7_pred4` | pass | pass |
| `p7_pred_cr3` | pass | fail (2 records) |
| `p7_pred_cr4` | pass | pass |
| `shared32_fit3_single` | pass | pass |
| `shared32_fit4_single` | pass | pass |
| `shared32_p3_stateless` | pass | pass |

[F] Historical arm names use the Phase 6 packet definitions. Names beginning with `p7_` use the frozen group-64 four-bit or rotated group-64 three-bit format and the original Phase 7 factorial predictor/feedback choice. The numerical screen exercises recorded operands on OLMoE layers 0–1, 2–3 and 12–13, and Granite layers 0–1, 2–3 and 20–21. The two-pair control repeats part of the first panel. [Protocol](TESTS.md)

## Localized remaining differences

| Architecture | Arm | Panel | Actual layer | Different bytes | Coordinate failures | Serialized fields sampled |
|---|---|---|---:|---:|---:|---|
| granite | `p7_cr3` | [0, 1] | 1 | 1 | 0 | intercept |
| granite | `p7_pred_cr3` | [0, 1] | 1 | 2 | 8 | intercept, slope |
| granite | `p7_pred_cr3` | [20, 21] | 21 | 2 | 0 | intercept, slope |

[E] The remaining-case records distinguish changed packet fields, disagreement already present in the input feedback state and different combined values on re-decoding the emitted packet. Up to 32 coordinates and 32 bytes are listed per failed case/layer. [Field localization and replay](remaining.json)

[E] An explanatory state-swap replay isolated feedback history as the sufficient cause in 3/3 failed case/panel combinations. For each fully explained case, the two first-layer packets agreed. Applying the reference q8 update to the compiled sender’s locally decoded return reproduced its stored q8 codes and scales exactly. The reference inverse rotation uses a dense matrix product and the compiled sender’s local decoder uses a butterfly reduction. Their different rounding can cross a q8 code boundary. Giving the compiled second encoder the reference history recovered the reference packet exactly. The reverse swap recovered the compiled packet. On the eight out-of-tolerance Granite coordinates, independently combining the emitted packet reproduced the offending BF16 values. This was a post-screen diagnosis on the same operands. [Swapped states and threshold-crossing examples](history_probe.json) · [Dense inverse](../../phase3/codec.py) · [Compiled inverse and feedback update](../../phase5/cuda/returns.cu)

[F] The experiment executed a shared CUDA C++ source under a CPU thread-block simulator on the M4. Offline compilation produced SM80 and SM90 PTX. Physical device launches, inter-rank transfer, model-level accuracy on that device and throughput are unmeasured. [Compilation receipts](offline.json) · [Reference and device reproduction commands](README.md)
