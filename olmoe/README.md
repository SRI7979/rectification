# OLMoE communication experiment

The primary comparison is next-token negative log-likelihood (NLL) for ErrorLedger and ordinary quantization at the same precision and placement. Both run the complete pretrained causal LM. See the [measured findings](FINDINGS.md).

## Reproduce the run

Use Python 3.12. The recorded full-model run uses the Apple M4 CPU with memory-mapped BF16 weights. The input cache needs about 13 GiB and downloads 27.7 GB of original weights. The preparer checks the publisher's SHA-256 for each source shard, rounds its FP32 values to BF16, and writes a memory-mappable shard. Conversion holds a few byte ranges in memory at a time. A completed cache works offline.

Run these commands from the repository root, with a fresh output directory.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r olmoe/requirements.txt
python olmoe/test_communication.py
python olmoe/prepare.py "$HOME/.cache/errorledger-olmoe"
TOKENIZERS_PARALLELISM=false python olmoe/evaluate.py "$HOME/.cache/errorledger-olmoe" olmoe-repeat --device cpu --windows 16 --length 128 --seed 1729 --threads 4
python olmoe/compare.py olmoe-repeat
```

On the research Mac the existing cache is at `~/Library/Caches/errorledger-olmoe`. Use that path to reuse the download. The M4 Metal backend passed a pretrained-layer test. Its full-model run was stopped during compilation under memory pressure. The runner also accepts `--device cuda` for a BF16-capable CUDA GPU with enough memory for resident weights and activations. Device kernels and tied router scores can yield different traces across platforms.

## Placement and communication

The checkpoint has 16 decoder layers, 64 experts per layer, 8 selected experts per token and 2,048 hidden channels. The router computes FP32 softmax and takes its top eight. This checkpoint uses the original softmax probabilities without renormalizing the selected eight. The model computes the selected expert MLPs and multiplies each result by its BF16 gate weight. These are the values the instrumented MoE intercepts. Attention, residual connections, normalization, vocabulary projection and every subsequent router execute in the model. [Checkpoint and configuration](https://huggingface.co/allenai/OLMoE-1B-7B-0125/tree/9b0c1aa87e34a20052389dce1f0cf01da783f654) · [Transformers implementation](https://github.com/huggingface/transformers/blob/v4.48.1/src/transformers/models/olmoe/modeling_olmoe.py)

For a run with G virtual GPUs, expert e lives on floor(e / (64/G)) in every layer. Flattened token position t has home rank t mod G throughout the forward. For each active token/sender pair, sum its gate-weighted contributions in FP32 and round the outgoing vector to BF16. A group whose sender equals the token's home rank bypasses the simulated wire. Combine decoded remote vectors and local vectors in FP32, round once to BF16 and return the result to the layer's residual connection.

Each remote vector uses symmetric, round-to-nearest integer reconstruction in groups of 32 consecutive channels. Each group has its own FP32 maximum-absolute-value scale divided by 2^(bits−1)−1. A zero group reconstructs to zero. Two bits use three levels. Ordinary quantization sends Q(y). ErrorLedger reads the FP32 residual r for the same token and sending rank, sends Q(y+r) and stores (y+r)−Q(y+r). Inactive pairs retain their residual. Local groups never access the ledger. Each independent model call creates fresh state. Windows occupy disjoint rows in the batch and cannot share residuals. The matched quantizers have identical scale representation and selection rules. The numerical scales and future routes can differ once their inputs diverge.

## Controls and measurements

- **Native BF16** executes the original Hugging Face model. Read-only hooks record the chosen expert IDs and the gate weights used by the model.
- **Quantization disabled** reruns the instrumented expert dispatch and combines in upstream expert order. The run requires bitwise-identical full-vocabulary logits and expert IDs on the recorded backend before proceeding.
- **Grouped BF16** runs each placement through the actual sender-group path with the low-bit codec disabled. Grouping changes BF16 rounding order. On every layer the runner also executes the original MoE on that same layer input and checks every channel against a floating-point summation bound. For k selected experts and BF16 unit roundoff u, the tolerance is ((k+2)u / (1−(k+2)u)) times the sum of absolute input contributions on that channel. The bound is local to the reduction. The run separately measures observed end-to-end differences from native BF16. Each quantized run also records comparisons against its matching grouped control.
- **Corpus** uses the raw WikiText-2 test split with its original rows joined by two newlines. The model tokenizer adds no special tokens. The runner stratifies the aligned, nonoverlapping windows by position in the test stream and samples one window per stratum with a fixed seed. It batches the selected windows as independent causal sequences. Perplexity is exp(total shifted NLL / scored tokens). Each window's first token supplies context. [Dataset and split](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1)
- **Logits** cover the full vocabulary at positions with a next-token target. RMSE, maximum absolute difference, top-1 disagreement and next-token accuracy use those same positions. Routing statistics cover all input positions and all layers. A changed set has at least one different expert among the top eight. The replaced-expert fraction counts missing individual experts and ignores reordering.
- **Communication** counts ideal packed return bytes on each method's actual remote routes. For H channels a grouped BF16 message takes 2H bytes. A low-bit message takes Hb/8 + 4H/32 bytes, including scales. Dispatch, indices, headers, padding, topology and collective scheduling are outside this accounting. Traffic counts vary if routing changes. The code reconstructs tensors locally and performs no network collective.
- **Overhead** reports actual dense FP32 ledger tensor bytes, logical residual reads and writes, and host time spent allocating and updating the ledger. The seen-pair bitmap is instrumentation shared across grouped methods. Forward wall time includes model execution, tracing and CPU communication emulation. The grouped controls additionally run a reference MoE per layer. Timings describe this implementation on this machine.
- **Paired uncertainty** uses the difference in mean window NLL, ledger minus plain. Negative values favor ErrorLedger. The descriptive 95% intervals use 10,000 paired window resamples, seed 1729. The same windows support all 12 comparisons. These intervals characterize variation within this sample.

## Output files

`manifest.json` records input and source hashes, model/data revisions, sample offsets, runtime versions and settings. `input_ids.npy` contains the exact token windows. Each `traces/*.npz` contains expert IDs and gate weights in [layer, window, position, top-k slot] order. `metrics.csv` contains one row per full model run, `windows.csv` supports paired comparisons, `grouped_parity.csv` contains the layerwise BF16 controls, `paired.csv` summarizes ledger versus plain, and `paired_nll.png` plots the paired differences and intervals. `verification.json` records the parity checks and the independent repeat of the 2-bit, 32-rank ledger run. For native and upstream-order controls, traffic counters are inapplicable and stored as zero with a blank savings fraction.
