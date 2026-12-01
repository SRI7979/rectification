# Ordered fitted-codec experiment

[F] The registered dense CPU quality codec and the CUDA-source encoder can emit different bytes on exactly the same inputs. Three architecture/arm combinations failed the strict first-two-layer gate. This diagnostic retains those original outcomes and tests a separate encoder. It preserves the packet layout, gate-weighted input, predictor, feedback recurrence, q8 storage and inverse fast transform. The new names start with ordered or shared32_ordered. All ordinary and predictive paths in the new comparison receive the same arithmetic at a given group size. [Original sampled gate](RATE_BENCH.md) · [Ordered CUDA source](fit_boundary.cuh) · [Device and distributed checks](fit_boundary.py)

[F] The signed forward transform uses a 128-term FP32 fused dot product in increasing input-channel order, matching the dense normalized basis formulation. The scale and intercept fit uses grouped FP32 sums with eight vector lanes, four independent partial sums, and an ascending final lane reduction. That order follows the contiguous small-row summation structure in the CPU implementation at the project’s pinned Torch version. FP64 is a distinct arithmetic policy and can change a rounding decision at the low-bit quantizer. The frozen fast inverse remains in the emitted-packet decoder. [Torch 2.7.1 sum implementation](https://github.com/pytorch/pytorch/blob/v2.7.1/aten/src/ATen/native/cpu/SumKernel.cpp) · [Frozen reference transform and packer](../../phase3/codec.py)

[F] Debugging used layers 0 and 1 of the portable OLMoE and Granite development captures. For each architecture, the two original groups and every distinct routed token/sender pair recurring in the two layers are checked with independent cold starts and exact reset repeats. Any corrected candidate must emit the same full header, packed codes and parameters as the CPU oracle at every tested row, satisfy the existing q8 and decoded-signal tolerances, and keep every combined coordinate within the original output tolerance. The previously unexamined layers 2→3 form a separate validation trajectory for the same implementation. Select every distinct recurring remote token/sender pair without replacement in that pair of layers. Never make a repair contingent on its result. Different layers here are another fixed-trajectory engineering test, outside any held-out LM quality family.

[D] A dense 128×128 transform requires 128 multiply–accumulate steps per coordinate, compared with seven butterfly levels in the original fast path. The ordered implementation also uses shared-memory exchanges for reductions. Both costs must enter any physical comparison. This candidate initially serves as a numerical compatibility control. A fast physical implementation requires its own latency evidence.

## Frozen decision

[E] On layers 0–1 the ordered translation emitted exactly the reference bytes for every arm on both architectures, including 37 OLMoE and 39 Granite concurrent revisits. OLMoE’s ordinary encoder previously rounded an intermediate assignment at channel 1863 from 1.499999762 to 1.5. Three final codes changed. The other two discrepancies crossed FP16 scale midpoints, also altering the fitted intercept. Double precision did not recover the ordinary OLMoE reference assignment on that input. Ten offline PTX modules compiled for SM80 and SM90. [Stage ablations](fit_boundary_mechanism.json) · [Host screen](fit_boundary_host.json) · [Offline compilation](fit_boundary_offline.json)

[E] Two independent Gloo processes also ran the compiled host translation for four layers, eight tokens, two reordered passes and 64 return packets per target arm. OLMoE ordered ordinary and predictive three-bit and Granite ordered ordinary and predictive four-bit emitted exact reference code and parameter bytes. Every combined output matched within the original tolerance. The OLMoE predictive path differed from the reference in 12 of 131,072 BF16 elements inside tolerance and Granite predictive in four of 65,536. [OLMoE](fit_boundary_gloo_olmoe.json) · [Granite](fit_boundary_gloo_granite.json)

**[E] Stop the ordered primary encoders.** On disjoint layers 2–3, OLMoE’s predictive stateless three-bit arm and Granite’s predictive single-history four-bit arm each differed by one wire byte and exceeded the frozen output tolerance in one coordinate at layer 3. The OLMoE denominator was 24,576 coordinates for 41 recurring pairs and Granite’s was 10,240 for 35 pairs. Both matched ordinary primaries passed. Eight of the twelve architecture/arm combinations emitted exact packets and met all tolerances on these additional layers. Captured trace parity depends on the inputs even at fixed width. This diagnostic is frozen. Its two-layer `check` eligibility alone cannot qualify it for physical timings or a full-model quality claim. The campaign excludes the ordered primary variants. [Untuned disjoint-layer results](fit_boundary_holdout.json)

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
work=$(mktemp -d)
python -B phase6/nvidia/fit_boundary_probe.py explain --output "$work/mechanism.json"
python -B phase6/nvidia/fit_boundary.py check --device cpu --output "$work/first-layers.json"
python -B phase6/nvidia/fit_boundary_probe.py holdout --device cpu --output "$work/disjoint-layers.json"
arch=olmoe
ordinary=ordered_p3_ordinary
predictive=shared32_ordered_p3_stateless
# For Granite use granite, ordered_fit4_ordinary and shared32_ordered_fit4_single.
python -B phase6/nvidia/fit_boundary.py prepare --world 2 --architecture "$arch" --tokens 8 --layers 4 --source portable --out "$work/fixture"
torchrun --standalone --nproc-per-node=2 phase6/nvidia/fit_boundary_gloo.py trace --backend gloo --fixture "$work/fixture" --candidate grouped_bf16 shared32_plain "$ordinary" "$predictive" --out "$work/trace"
python -B phase6/nvidia/fit_boundary_gloo.py verify --fixture "$work/fixture" --out "$work/trace" --report "$work/rank.json"
```

[F] The layer 0–1 result stores names at `architectures[model].eligible`; the disjoint screen stores names at `results[model].eligible`. Rows numbered 0 and 1 in each disjoint diagnostic represent actual layers 2 and 3, respectively. The encoder names in these lists are scoped to the recorded device and their panels. [Probe entry point](fit_boundary_probe.py)
