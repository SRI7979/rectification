# CUDA return codecs

[F] The CUDA C++ source implements the ten candidates in the Phase 5 registry across seven compile-time specializations. An eight-rank sender can encode one contiguous BF16 or FP32 grouped, gate-weighted expert sum per remote token. A receiver retrieves its independent FP32 prediction vector and adds the decoded residual before accumulation. The predictor projections and expert grouping are charged separately by the distributed harness. The device source, transport binding, correctness checks and official API documentation are linked below. [CUDA source](returns.cu) · [Python binding](../cuda_codec.py) · [CuPy RawModule](https://docs.cupy.dev/en/stable/reference/generated/cupy.RawModule.html) · [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html).

## Wire and precision

[F] Integer headers and floating-point parameters use little-endian byte order. The existing 16-byte header carries token, sender, home, layer, bit width, log2 group size, scale-byte width, feature width and flags. The payload is followed by the transmitted parameter arrays. The static job manifest identifies the codec. Each message length is a multiple of 16 or 8 at the two evaluation widths. The code has no per-message padding. Additional padding and count traffic introduced by the chosen transport are accounted for by the distributed harness. [Frozen physical format](../../phase3/codec.py) · [Independent transport verifier](../dist/verify.py).

| Format | Value bytes for H=2,048 | Parameter bytes | Header bytes | Physical return bytes |
|---|---:|---:|---:|---:|
| Grouped BF16 | 4,096 | 0 | 16 | 4,112 |
| Four-level fitted, G32 | 512 | 256 | 16 | 784 |
| Rotated LS, G16 | 512 | 256 | 16 | 784 |
| Signed rotated symmetric, G256 | 768 | 16 | 16 | 800 |

[F] Fitted coding chooses initial nearest-even codes, fits slope and intercept, casts slope then intercept to binary16 and reassigns the low-first 2-bit codes from those transmitted values. The rotated LS reference uses a length-32 normalized Walsh–Hadamard transform and four frozen levels. The 3-bit reference uses deterministic PCG64 signs, a length-128 normalized transform, binary16 peak/3 per 256 channels and signed indices −3 through +3. Eight 3-bit indices pack into three bytes. The smallest code wins a midpoint tie for LS. Prediction choice flags 0, 4 and 8 select full, zero and half predictions. These reuse the 16-bit flags field while preserving rotation bit 0. [Frozen parameter fit](../../phase3/offset.py) · [Kernel and flags](returns.cu).

[F] Each block owns 256 consecutive channels of one record. The fitted encoder retains the values across reductions and packs four 2-bit decisions per byte. Warp shuffles implement 32-wide transforms, and two shared-memory exchange stages extend them to 128. The inverse transform runs on each endpoint where required. Width-specific normalizations, FP16, BF16, nearest-even conversion and FP32 with multiply-add contraction disabled are explicit. All active lanes participate in each warp collective. The fused home kernel loops over physical ranks in ascending order, includes its local BF16 return at its own rank, sums in FP32 and casts once to BF16. [Kernel implementation](returns.cu).

[F] For each bank, INT8 histories occupy consecutive channels per compact remote slot with a separate binary16 scale per 64 channels. The encoder reads its old row, reconstructs the local decoded residual, updates the selected CR or EMA state and writes fresh codes and scales. No near-term reuse is assumed. Each independent forward starts from zero. Store keys are token/sender pairs and must be unique in a launch. The caller constructs the map excluding local senders, verifies it with `validate_plan` and allocates only its rank’s remote capacity. The kernel’s trusted entry points require valid in-range slots and finite model inputs. Marking a route plan valid also requires correct packet/header correspondence at the transport layer. [Host contract](../cuda_codec.py) · [Frozen q8 store](../../rectification_v1/method.py).

[D] One bank consumes H+2H/64 bytes per eligible remote slot. Each visited bank logically reads and writes this amount. At H=2,048 this is 2,112 resident bytes and 4,224 logical bytes per message per bank per visit. Stateless coding allocates zero history bytes. DRAM transactions, cache hits and device time require physical measurements. Each butterfly performs one addition or subtraction per channel per stage, giving H log2(B) such operations for a forward or inverse transform of block length B. [Kernel](returns.cu).

## Independent numerical and compiler checks

[F] The bundled fixture contains genuine BF16 grouped returns and the FP32 prediction for three revisited OLMoE development token/sender pairs at layers 0, 3 and 8. The 1,024-channel fixture uses the first half of each OLMoE row. It tests a second kernel width. Granite-specific accuracy and expert activity require the independent Granite benchmark. The source trace and weight SHA-256 digests, plus a deterministic reconstruction script, are included. [Fixture provenance](../cuda_results/fixture.json) · [Rebuild fixture](../cuda_fixture.py).

[F] The CPU verification tool compiles the identical device function bodies as C++17. A stackful cooperative scheduler supplies 256 lanes, warp exchanges, barriers and explicit rounding conversions. The historical PyTorch/NumPy implementation produces reference packets and q8 states independently. The check exercises header bytes, fields, offsets, sizes, output order, all three flags, never-visited and revisited slots, permuted incoming packets, sender/receiver equality, reset and zero gain from nonzero history. It also probes constant groups, zeros, midpoint ties and subnormal binary16 scales. The simulator schedules eligible warps independently in a seeded order, synchronizes 32 lanes for each shuffle and requires all warps to reach each block barrier. Blocks run sequentially. Set `RECT_FIBER_SEED` to change the warp scheduling order. NVIDIA scheduling, data races across simultaneous blocks, CUDA runtime and hardware performance require hardware verification. [Simulator](host_ops.hpp) · [Gate](../cuda_check.py).

[F] Cross-compilation uses Clang's CUDA frontend to lower with NVVM kernel metadata. LLVM's NVIDIA backend then emits SM80 PTX. All seven specializations export encoder, standalone decoder and fused combine entries. PTX is a virtual instruction set. Driver assembly, actual CUDA execution and comparison against distributed hardware remain separate verification stages. [Offline compiler](../cuda_offline.py) · [PTX build evidence](../cuda_results/offline_build.json).

## Local observations

[E] Across the 20 candidate/width cases, the three-visit fixture gave 180 packet observations. The same-source CPU simulator matched the frozen encoder across 2,880 header bytes, 124,416 payload bytes and 24,624 parameter bytes. All 165,888 active q8 codes and 2,592 active binary16 scales matched. Local reconstruction and packet decoding matched exactly under the same arithmetic; 276,480 combined BF16 coordinates matched the independently ordered sum. The checked-in report includes digests for each candidate’s captured packets and active histories. The remote CUDA gate checks the historical M4 digests as well as the local frozen reference. [Host parity report](../cuda_results/host_parity.json).

[E] An initial check requiring relative L2 ≤ 10⁻⁶ against the historical dense FP32 rotation failed for wide 3-bit, reaching 1.79 × 10⁻⁶ on identical physical packets. A separate dense FP64 inverse rotation on the same transmitted codes gave at most 2.06 × 10⁻⁸ relative L2 for the factorized transform and 1.78 × 10⁻⁶ for the historical dense FP32 implementation. The revised launch gate preserves exact captured packet and q8 state requirements, checks the fast transform against FP64 and checks host/device FP32 decoder differences against a transform-length-dependent forward-error bound. [Initial failed probe](../cuda_results/host_probe.json) · [External FP64 oracle and gate](../cuda_check.py) · [Updated measurement](../cuda_results/host_parity.json).

[E] A constant and a synthetic subnormal-scale row changed 96 rotated 2-bit payload bytes relative to the historical dense reduction. Of the differing channel indices, 160 had zero transmitted scale, and 56 had nonzero scale with adjacent decisions at a midpoint within the forward transform’s FP32 rounding tolerance. Maximum reconstructed coordinate difference was 5.32 × 10⁻⁷. A strict claim of bitwise equality on arbitrary inputs would therefore be false. [Degenerate-input controls](../cuda_results/host_parity.json).

[E] A separate random sample contained 32 real OLMoE remote messages at each of layers 2, 7 and 14, evaluated with fitted, rotated, shared32 stateless and wide 3-bit encoding. All 786,432 value codes agreed. Three of 384 records had different binary16 parameter bytes, one rotated LS record and two predictive fitted records. Five of 75,264 parameter bytes differed. The largest per-family RMS reconstruction difference relative to signal RMS was 2.49 × 10⁻⁶. These are direct return measurements on development traffic. Downstream quality depends on propagation and rerouting through the model. [Stratified audit](../cuda_stress.py) · [Raw observations](../cuda_results/host_stress.json).

[D] For a normalized orthogonal Hadamard matrix with block width B, exact arithmetic preserves each input block’s L2 norm. With FP32 unit roundoff u = 2⁻²⁴, the error bound for a B-term dot product uses γ = (B+1)u/(1−(B+1)u), allowing normalization and accumulation. The check compares the largest coordinate difference per block to 2γ times its norm for the two FP32 evaluation orders. This is a bound for inverse-transform arithmetic on the same physical packet. Discrete encoder decisions, routing and end-to-end logits require empirical comparison. [Numerical implementation](../cuda_check.py).

## Reproduction

[F] Run from the repository root with the project's Python dependencies and a C++17 clang compiler. For the optional offline IR-to-PTX step, install llvmlite 0.50.0 into the disposable environment. The evidence records the exact compiler and target settings. Setting `RECT_KERNEL_CACHE` redirects the CPU simulator build cache.

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
python phase5/cuda_check.py --device host --output /tmp/rect-host.json
python phase5/cuda_offline.py --output /tmp/rect-build.json --ptx-dir /tmp/rect-ptx
# With the frozen Phase 4 development trace cache available:
python phase5/cuda_stress.py --device host --output /tmp/rect-stress.json
```

[F] CUDA runtime testing requires an already available NVIDIA SM80-or-newer GPU, a compatible CUDA driver, CUDA-enabled PyTorch and a CuPy build matching the toolkit. The CuPy path compiles with NVRTC on first use. It launches on the active PyTorch stream, exchanging tensor views through DLPack. A single device suffices for numerical checks. Actual distributed CUDA measurements require at least two CUDA GPUs with NCCL and a documented interconnect. The physical CUDA run must create its own passing report on the benchmark device before timing. [CuPy interoperability](https://docs.cupy.dev/en/stable/user_guide/interoperability.html) · [Distributed harness](../dist/dist_runner.py).

[F] The following Linux setup targets an existing CUDA 12.6 installation with NVRTC visible to CuPy. It pins the project's PyTorch version and an official CuPy wheel. Physical verification remains pending. [PyTorch wheel table](https://pytorch.org/get-started/previous-versions/) · [CuPy CUDA 12.6-compatible package](https://pypi.org/project/cupy-cuda12x/13.6.0/) · [Historical Python requirements](../../olmoe/requirements.txt).

```sh
python3.12 -m venv /tmp/rect-cuda-env
. /tmp/rect-cuda-env/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r olmoe/requirements.txt cupy-cuda12x==13.6.0
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
python phase5/cuda_check.py --device cuda --output /tmp/rect-cuda-check.json
python phase5/bench_cuda.py --gate /tmp/rect-cuda-check.json --output /tmp/rect-cuda-bench.json
```

[F] `CudaCodec(candidate,width,world,device)` accepts positive widths divisible by 256 and representable in the frozen uint16 field. Operations take contiguous tensors on that device. `encode` accepts grouped vectors, int32 token IDs, sender IDs, an integer layer and optional FP32 predictions, uint8 flags and int32 compact slots. A compensated caller passes its own `state(capacity)` object and resets it before the next forward. `decode` accepts packed uint8 rows and the receiver-derived prediction. `combine` adds a BF16 local contribution to remote packets selected by a [token,rank] int32 index with −1 for absent rows. A caller handling a rank-local subset passes explicit int32 home IDs. The same API can run in the host verification simulator. [Binding](../cuda_codec.py) · [Distributed caller](../dist/dist_runner.py).
