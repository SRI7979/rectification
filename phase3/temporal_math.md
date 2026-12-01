# Temporal compensation, transported error and ownership

## What cancels

Index transmissions within one independent forward by token and state owner. For the ordered events of one such pair, yᵢ is the actual gate-weighted outgoing group vector, s₀ = 0 the initially empty state, aᵢ the causal gain on arrival, and Qᵢ the encoder followed by the packet decoder. Represented-state storage, for example BF16 rounding, introduces error cᵢ.

```text
uᵢ = yᵢ + aᵢ sᵢ₋₁       qᵢ = Qᵢ(uᵢ)
zᵢ = uᵢ − qᵢ             sᵢ = zᵢ + cᵢ
dᵢ = qᵢ − yᵢ = sᵢ₋₁ − sᵢ + (aᵢ − 1)sᵢ₋₁ + cᵢ
Dₙ = Σᵢ dᵢ = −sₙ + Σᵢ (aᵢ − 1)sᵢ₋₁ + Σᵢ cᵢ         (i = 1,…,n)
```

These are exact-arithmetic identities for a finite sequence. A nonzero initialization adds s₀. Summing Dₙ across owners gives the token’s raw accumulated error on its *actual* trajectory. Unit gain and exact storage eliminate the last two sums. Constant fractional gain leaves −(1 − a) Σᵢ sᵢ₋₁. Gains based on age, magnitude or accessible past state use their realized event-specific values in the same formula. A gain of zero yields ordinary quantization. Rounding during the computation of uᵢ and zᵢ introduces arithmetic errors beyond storage. Replay checks numerical closure independently in FP64. The direct sum precedes the receiver’s final BF16 cast and residual additions.

For layer gap d the age rule uses gain 0.75 × 0.8^(d − 1). Immediate visits preserve the frozen gain. Writing this as a constant times γ^d requires rescaling the leading factor by 1/γ. Terminal residuals cannot obtain another send opportunity in this forward. Every noninitial send reads one previous residual, and every nonterminal write is read once. The two counts coincide after aggregation but belong to different layers. Weighting opportunities by residual energy can change the interpretation.

## Heterogeneous errors and depth

Let pᵢ = Qᵢ(yᵢ) − yᵢ denote ordinary increments on a fixed input trace. With full feedback and exact state storage, the squared norm of the total compensated error per token depends on the final states sₖ,* for owners k. Ordinary squared error contains the sum of all ‖pᵢ‖² plus all within-token cross terms 2⟨pᵢ,pⱼ⟩ for i < j. Compensated squared error contains the sum of final-state energies plus their within-token cross terms. Summing each expression across tokens gives a deterministic identity. If cross terms are negligible, and all increments and terminal states have the same mean-square size, the ordinary-to-compensated RMS ratio is approximately √(N/K). Here N counts sends and K counts visited token–owner pairs. Unequal state energies give the diagnostic

```text
R_energy = √(Σᵢ ‖pᵢ‖² / Σₖ ‖sₖ,*‖²)
```

This ratio requires running both algorithms on the fixed messages. It explains retrospective direct-error measurements. A prospective estimator for a new model or an end-to-end accuracy bound would require further assumptions.

Let Tᵢ be the derivative mapping a perturbation at send i to a particular downstream observable, e.g. the full output logits on a common differentiable routing region. This map can mix token positions through causal attention. Within a linearization the transported contribution from one owner is

```text
Σᵢ Tᵢdᵢ = −Tₙsₙ + Σᵢ₌₁…ₙ₋₁ (Tᵢ₊₁ − Tᵢ)sᵢ
              + Σᵢ₌₁…ₙ Tᵢ[(aᵢ − 1)sᵢ₋₁ + cᵢ].
```

The linearization requires a locally stable routing region, small perturbations, a common expansion path and differentiable intervening operations. Even when two raw corrections sum to zero, their effects can add if their transport maps differ. Delay length alone need not be harmful when the maps act similarly on the residual. Changes to the top-eight set, BF16 threshold crossings, different expert values and attention can invalidate this first-order account. The live delayed-subtraction probe directly measures the finite-amplitude response, including these nonlinear contributions.

## Who can own a correction

**Sender-local ledger.** A sender knows its gated contribution, its own packet and decoder, the model layer, token ID and its local state. A rank-local timestamp costs one byte per retained token–sender in the 16-layer probe. The frozen constant-gain algorithm needs no timestamp. The receiver needs shared codec configuration and the packet. Gains, ages and stored errors need no wire fields with this design.

**Exact receiver-owned ledger.** For a given publicly observable packet b, suppose at least two possible sender values y and y′ encode to b with the same other receiver information. A deterministic exact correction f(b) would have to equal both y − decode(b) and y′ − decode(b). The triangle inequality gives a worst-case reconstruction error of at least half the distance between y and y′. Randomization cannot recover both exactly with probability one. A concrete affine-group collision fixes the extrema at −1 and +2 and sets one interior BF16 channel to +0.125 or −0.125. The scale, zero point and every packed value code are identical. The exact desired residuals differ by 0.25 on that channel. Conditioning on earlier public packets does not remove independent current ambiguity. Exact disambiguation among M distinct feasible residuals per packet requires at least ⌈log₂ M⌉ additional worst-case bits for a fixed-length side message. The statement allows other exact side information or model-specific restrictions. A deployment must account for their costs.

**Approximate receiver correction.** For a known deployment distribution, the optimal conditional mean under squared reconstruction error is E[y | b, public history] − decode(b). This estimator could use shared calibration. It cannot recover instance-specific errors indistinguishable to the receiver, and prediction quality can degrade with a distribution shift. The calibrated reconstruction levels in Phase A are one low-cost way to change the conditional reconstruction.

**Explicit side information.** Our stateless sketch computes the true sender residual, stores its mean in each 64-channel block, quantizes the 32 means to signed INT8 with a single FP16 global scale, and sends these 34 extra bytes in the same packet. The receiver adds each decoded mean to all 64 block entries. The original 16-byte header can indicate this fixed protocol with an existing flag. This costs 818 bytes versus 784 at two bits, adds zero dispatch bytes and needs zero persistent state. Computing the residual means takes roughly 2,016 intra-block additions plus 32 averages, a max-absolute scale reduction and 32 code conversions. Decoding adds 32 scale multiplies and 2,048 adds. The trace implementation checks actual INT8 and FP16 storage and decoder round trip. It is an immediate approximation with explicit communication.

**Changing the owner.** Reading another sender's exact residual requires a mechanism to transfer it. A shared token- or node-level owner can receive lossless corrections from all contributing senders, synchronize their sum, then redistribute correction information to the next sender. Transfers might use small side sketches, colocated shared memory or separate dispatch. Their required bandwidth, visibility and scheduling depend on the architecture. The synthetic shared-parent experiment grants this access solely to isolate grouping at a controlled reuse cadence. Its results cannot establish distributed feasibility. The one-off late cancellation probe likewise uses privileged access to a known previous grouped perturbation.
