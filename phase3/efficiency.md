# Runtime and workspace evidence

The fixed-Hadamard 2-bit fitted codec took 1.424 ms to encode and 0.390 ms to decode 110 real sender returns with one configured PyTorch CPU thread on the M4. The v1 affine codec at the same 784-byte packet size took 0.528 and 0.200 ms. The fitted codec measured a quality–compute trade-off even when it used fewer bytes. These times cover numerical parameter rounding, bit packing, the header and reconstruction. They exclude network transport.

## Packet path

The input is every remote grouped BF16 return at layer 6 of the archived 24-position development trace. Width is 2,048. The script precomputes packet-independent inputs and lookup constants, warms operations for four rounds, rotates the order of stages and records 21 timings each. Values below are milliseconds per 110 messages. In a real temporal sender, reconstruction from retained indices and encoded parameters can supply its local residual without unpacking its own wire packet. That reconstruction is an *additional* cost. The centralized quality simulator shares the receiver's reconstruction with the simulated sender. Measurements used a low-priority process with one configured PyTorch CPU thread alongside other study work. We did not instrument the system BLAS thread count. Raw interquartile ranges, trials and source digests are archived. [Timing and allocation measurements](efficiency_results/measurements.json)

| Packet | Bytes/message | Construct and pack | Receiver unpack and decode | Sender reconstruction from retained codes |
|---|---:|---:|---:|---:|
| Grouped BF16 | 4,112 | 0.063 | 0.028 | — |
| v1 affine 2-bit, group 32 | 784 | 0.528 | 0.200 | 0.106 |
| Signed H32 + v1 affine, group 32 | 784 | 0.590 | 0.252 | 0.159 |
| Fixed H32 + fitted 2-bit, group 16 | 784 | 1.424 | 0.390 | 0.296 |
| Fixed H32 + fitted 2-bit, group 32 | 656 | 1.321 | 0.388 | 0.294 |
| Fitted 2-bit, group 16, identity | 784 | 1.414 | 0.362 | 0.266 |
| Signed H128 + fitted 3-bit, group 32 | 912 | 2.485 | 1.816 | 0.326 |
| Signed H128 + fitted 3-bit, group 64 | 848 | 2.510 | 1.812 | 0.329 |
| Fitted 3-bit, group 32, identity | 912 | 2.547 | 1.803 | 0.265 |
| Fixed H32 + fitted 2-bit + static spatial, group 16 | 784 | 3.488 | 0.399 | 0.299 |

The fitted codecs use one offset-free FP16 group scale, a constant lookup table, RMS initialization, and one least-squares scale refinement. Two-bit group 16 has 512 code bytes, 256 scale bytes and a 16-byte header, matching the v1 payload size with different side information. Three-bit group 32 has 768, 128 and 16 bytes respectively. The 3-bit Python/NumPy packer expands the bit representation before packing and unpacking. Three-bit decoding from retained codes avoids this work and measured 0.326 ms with the H128 transform. A native packer might change the cost profile.

A dense, normalized Hadamard block of width $B$ performs $H(2B-1)$ scalar multiplies and adds per transform when counting an FMA as two operations. For $H=2048$, that gives 129,024 operations for H32 and 522,240 for H128. A fast butterfly could use 10,240 or 14,336 adds/subtractions respectively, plus up to 2,048 normalization multiplies and 2,048 optional sign changes. The full-model simulator used the dense implementation. A separate eager-butterfly measurement appears below. A plain message needs forward and inverse transforms. A temporal sender also needs the inverse or an equivalent local reconstruction in the residual's coordinate system. A receiver's decode costs the same for ordinary, CR and Echo with the same wire format.

Learned scalar levels occupy 16 bytes for two bits and 32 bytes for three bits, per fitted codebook per endpoint, in the current FP32 table representation. Fixed H32 and H128 basis matrices occupy 4 KiB and 64 KiB per cached basis. A signed transform also caches an 8 KiB FP32 sign vector generated from the fixed seed and deterministic PRNG. Constants can be regenerated once per replica. A static router direction needs 8 KiB per active layer at the sender. The receiver needs neither a spatial direction nor a ledger. Job manifests, seed values and codebook distribution are setup and do not recur in every packet. Common model weights and Python container overhead are outside these tensor sizes.

### Logical data movement

For a serializer taking one FP32 sender vector and producing a contiguous packet of $B$ bytes, the interface reads 8,192 input bytes and writes $B$ packet bytes. The reference decoder reads that packet and writes 8,192 bytes of reconstructed FP32 values. At $B=784$, these boundary transfers total 17,952 local bytes across the two endpoints per return, before expert grouping, internal codec temporaries or state accesses. They count each packet once at each endpoint and do not imply that all bytes reach DRAM. A retained-code sender reconstruction reads 2,048 local uint8 indices plus the encoded group parameters and produces the same 8,192-byte vector, subject to fusion with state updates. In a BF16-native fused implementation the input and output interface widths can change. Add the actual logical history reads/writes from the table below for the selected CR or Echo store. Hardware counters would be needed to measure physical cache and DRAM traffic.

## Temporary workspace

The profiler measures peak incremental native PyTorch CPU tensor allocation from allocator events. A separate pass measures peak Python/NumPy traced allocations and verifies that a known NumPy allocation is observable. Each starts with warmed codebooks and inputs, including any packet or retained codes required by that stage. Values include the stage's output. The two maxima can occur at different times. Additional BLAS scratch, allocator arenas, interpreter RSS, whole-model activations, and device-specific workspace are outside this measurement.

| 110-message stage | Encode tensor / Python–NumPy MiB | Decode tensor / Python–NumPy MiB |
|---|---:|---:|
| Grouped BF16 | 0.43 / 0.43 | 0.86 / 0.43 |
| v1 affine 2-bit | 1.91 / 0.22 | 3.49 / 0.32 |
| Fixed H32 + fitted 2-bit, group 16 | 4.59 / 0.19 | 3.49 / 0.32 |
| Signed H128 + fitted 3-bit, group 32 | 4.55 / 1.39 | 4.32 / 1.51 |
| Fixed H32 + fitted 2-bit + static spatial | 17.30 / 0.19 | 3.49 / 0.32 |

The live simulator processes the packet codec in chunks of at most 128 remote vectors. Its grouping stage still materializes all active expert contributions and sender sums for a layer. With $T$ positions, native BF16 top-8 contributions alone use $2T\times8\times2048$ bytes, and their temporary FP32 conversion can use $4T\times8\times2048$ bytes. Each FP32 grouped matrix uses $4N_\text{active}\times2048$ bytes. Real expert-parallel senders would see only their locally owned subset. Whole-process peak memory cannot be inferred by adding these maxima.

## Compensation costs

The state benchmark uses 110 active token–sender pairs, a fixed simulated decode, and repeated reads, feedback and writes to warm persistent stores. It includes compact indexing and the actual FP32/BF16/INT8 reconstruction or conversion. Wire quantization is timed separately. Persistent sizes below are derived from the validated store for eight ranks and 2,048 token positions. Logical state bytes are one effective read plus one effective write, excluding cache misses, allocations, repeated indexing, diagnostic fields and all network packets. FP32 stores include home rows. Compact BF16 and INT8 stores omit home rows. INT8 state holds 2,048 signed codes and 32 FP16 scales per row.

| History | Storage | Persistent MiB | Logical bytes per send | State step ms/110 | Temporary tensor peak MiB |
|---|---|---:|---:|---:|---:|
| CR | FP32 | 128.000 | 16,384 | 0.187 | 2.58 |
| CR | BF16 | 56.000 | 8,192 | 0.277 | 3.87 |
| CR | INT8 | 28.875 | 4,224 | 0.683 | 4.55 |
| Echo adaptation | FP32 | 256.000 | 32,768 | 0.489 | 6.88 |
| Echo adaptation | BF16 | 112.000 | 16,384 | 0.667 | 6.88 |
| Echo adaptation | INT8 | 57.750 | 8,448 | 1.494 | 7.12 |

For a 784-byte fitted CR/INT8 packet the codec and store medians imply roughly 1.424 + 0.296 + 0.683 ms of sender work and 0.390 ms of receiver work per sample chunk. The compact Echo adaptation substitutes 1.494 ms for the state step. These are separable warm-stage measurements. Eager timing cannot predict deployment break-even across computation, memory traffic, overlap and link bandwidth. A real fused encoder might exploit intermediate values or overlap operations. No physical transport was run.

## Reproduction

Run from the repository root after trace capture and development calibration. A fresh output path preserves the recorded artifact.

```sh
PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false nice -n 15 \
  "$HOME/Library/Caches/errorledger-env/bin/python" phase3/efficiency.py \
  --out /tmp/rectification-phase3-efficiency.json
```

## Three-bit packing follow-up

A standalone specialization packs eight three-bit fields directly into three bytes and reconstructs indices with shifts and masks. It uses the same little-endian field order as the full-model study. Tests compared every scalar value in every field position, random codes, arbitrary raw packets, and the complete header, parameters, codes and decoded tensors from the development messages. All comparisons matched exactly. This was a separate post-screen experiment. Full-model results above use the original serializer.

On the same 110 real messages the packing-only median fell from 1.126 to 0.123 ms, and unpacking-only from 1.475 to 0.161 ms. End-to-end fitted three-bit packet construction was 2.530 versus 1.497 ms and decode was 1.885 versus 0.504 ms within the follow-up run. Incremental Python/NumPy peak on decode fell from 1.51 to 0.30 MiB. These are local CPU implementation effects at fixed packet contents and communication bytes. [Source](efficiency_packing.py) · [Measurements and correctness checks](efficiency_results/packing.json)

```sh
PYTHONDONTWRITEBYTECODE=1 nice -n 15 \
  "$HOME/Library/Caches/errorledger-env/bin/python" phase3/efficiency_packing.py \
  --out /tmp/rectification-phase3-packing.json
```

## Dense versus butterfly Hadamard on the CPU

A second standalone test measured an eager PyTorch implementation of the staged Hadamard butterfly on the same 110 messages. Fixed H32 took 1.073 ms for the butterfly and 0.040 ms for the dense multiply. Signed H128 took 1.187 and 0.069 ms, respectively. Allocating intermediate tensors and launching operations at each stage carries a cost in this implementation. A fused kernel remains a separate question.

The butterfly's FP32 inverse round-trip relative RMS error was below $9\times10^{-8}$ for both sizes. Although mathematically equivalent, different reduction orders changed two of 225,280 code indices at two bits and one index at three bits. Both cases reproduced all encoded parameter bytes. Changing the implementation of the transform would therefore require rechecking model parity and quality. [Standalone test](efficiency_hadamard.py) · [Timing and precision measurements](efficiency_results/hadamard.json)

```sh
PYTHONDONTWRITEBYTECODE=1 nice -n 15 \
  "$HOME/Library/Caches/errorledger-env/bin/python" phase3/efficiency_hadamard.py \
  --out /tmp/rectification-phase3-hadamard.json
```

## Strong ordinary slope/intercept challengers

Development promoted an unrotated 2-bit/32-channel codec and a signed H128 3-bit/64-channel codec that fit both a slope and an intercept. Both parameters are transmitted in FP16. At two bits the packet has 512 code bytes and 256 parameter bytes. At three bits it has 768 and 128 respectively. Each adds the 16-byte header. No calibrated codebook needs distribution. The 3-bit configuration uses the same fixed basis and sign vector as the other signed H128 codecs.

| Follow-up run, 110 messages | Bytes | Encode ms | Receiver decode ms | Retained-code sender ms | Encode tensor / Python–NumPy MiB | Decode tensor / Python–NumPy MiB |
|---|---:|---:|---:|---:|---:|---:|
| Reference v1 affine / 32, 2-bit | 784 | .573 | .224 | .120 | 1.91 / .22 | 3.49 / .32 |
| Fitted slope/intercept / 32, 2-bit | 784 | 1.705 | .319 | .156 | 3.63 / .22 | 3.49 / .32 |
| Reference H128 nonuniform / 32, 3-bit | 912 | 3.336 | 2.291 | .414 | 4.55 / 1.39 | 4.32 / 1.51 |
| H128 slope/intercept / 64, 3-bit | 912 | 2.568 | 2.217 | .228 | 4.39 / 1.40 | 4.31 / 1.51 |

These 31 one-thread timings used the same development vectors. Compare medians within this follow-up because the concurrent model workload and system temperature can vary between runs. The initial microbenchmark's exact pre-challenger codec source is preserved under its recorded SHA-256 digest. [Measurements](efficiency_results/offset.json) · [Earlier source snapshot](efficiency_results/initial_codec.source)

```sh
PYTHONDONTWRITEBYTECODE=1 nice -n 15 \
  "$HOME/Library/Caches/errorledger-env/bin/python" phase3/efficiency_offset.py \
  --out /tmp/rectification-phase3-offset.json
```
