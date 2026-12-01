# Reproducing the Phase 7 experiments

[F] The reference host is an Apple M4 with 16 GiB unified memory. The model runs use CPU BF16. The Metal predictor test uses the local GPU. Use the versions recorded in the environment file and the exact model, tokenizer and calibration caches checked by the Phase 6 receipts. OLMoE and Granite weights are memory-mapped on the same machine. The eight-rank placement is virtual. [Local environment](environment.json) · [Checkpoint verification](../phase6/quality/checkpoints.py) · [Pinned checkpoints](../phase6/quality/results/checkpoints.json)

## Verify the released evidence

```sh
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
py="$HOME/Library/Caches/errorledger-env/bin/python"
"$py" -B phase7/seal.py check
"$py" -B phase7/verify.py
```

[F] The manifest checks every file in this release and every historical file, including tree membership. The second command also rebuilds statistical decisions from per-article evidence. The full data-allocation audit can independently verify the pinned WikiText source shards in the host cache. The primary-source bibliography checker needs an internet connection to compare current publisher metadata with the recorded edition. [Data allocation](design/sample.py) · [Freshness audit](design/audit.py) · [Bibliographic audit](references/verify.py)

## Recompute the local frontier

[F] Use a new copy of the repository for regeneration. The example copies the historical releases and frozen design into a fresh temporary directory. It omits the former cohort outputs and decision records so the scorer executes each authorized forward anew. Cache verification uses the original published model hashes. Existing release files remain available for comparison.

```sh
replay_dir=$(mktemp -d)
rsync -a --exclude='/phase7/frontier/results/' --exclude='/phase7/design/looks/' \
  --exclude='/phase7/design/attestations/' --exclude='/phase7/sha256.json' \
  --exclude='/phase7/audit.json' ./ "$replay_dir/"
cd "$replay_dir"
caffeinate -i "$py" -B phase7/frontier/cohort.py --workers 2 --threads 2
"$py" -B phase7/design/attest.py --record
```

[F] On macOS the awake assertion protects against idle sleep. Complete batches are atomic and input-bound. Restarting the last scorer command resumes the prefix required by the registered rule. The terminal decision supplies the argument N to the descriptive commands below. Runtime and host timing receipts vary across runs.

```sh
N=$("$py" -B -c 'import json,pathlib; x=json.loads(sorted(pathlib.Path("phase7/design/looks").glob("look*.json"))[-1].read_text()); assert x["stop"]; print(x["n"])')
"$py" -B phase7/frontier/describe.py --look "$N"
"$py" -B phase7/frontier/report.py --look "$N"
```

## Conditional work

[F] At a successful local gate, use the DeepSeek runbook only on explicitly authorized hardware. Its scorer checks the local decision and hashes before pretrained inference. The free, random-weight operator check exercises calibration, parity, routing and packet bytes on CPU. [DeepSeek runbook](deepseek/REPORT.md)

[F] After a failed WP1 gate, reproduce WP3 from its hardware protocol, keeping the machine quiet for registered timings. For the development-only rate sweep, start a fresh copy that omits the generated `phase7/mechanism/matched/` directory and `phase7/mechanism/mismatch.json`. Preserve the terminal WP1 batches and look records for this analysis. Execute the two model jobs sequentially to fit in 16 GiB.

```sh
caffeinate -i "$py" -B phase7/mechanism/matched.py olmoe --threads 2
caffeinate -i "$py" -B phase7/mechanism/matched.py granite --threads 2
caffeinate -i "$py" -B phase7/mechanism/mismatch.py --output phase7/mechanism/mismatch.json --threads 2
"$py" -B phase7/mechanism/check_mismatch.py
"$py" -B phase7/mechanism/squeeze.py
"$py" -B phase7/mechanism/figures.py
"$py" -B phase7/mechanism/report.py
```

[F] The CUDA references, archived real-message operands, compiler assumptions and unchanged tolerances have separate reproduction instructions. Host translation and offline compilation each have a different acceptance meaning from physical-device execution. [Integer predictor and timing](integer/README.md) · [CUDA reproduction](cuda/README.md)
