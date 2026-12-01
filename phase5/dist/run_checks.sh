#!/usr/bin/env bash
set -euo pipefail
: "${CACHE:?set CACHE to your fixture parent}"
: "${N:?set N to number of ranks}"
: "${FIXTURE:?set FIXTURE to your prepared fixture directory name}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
backend=${BACKEND:-gloo}
port=${MASTER_PORT:-29511}
reports=${REPORT_DIR:-"$CACHE/reports"}
output="$CACHE/$FIXTURE-$backend-check"
mkdir -p "$reports"
python -m torch.distributed.run --nnodes=1 --node-rank=0 --master-addr=127.0.0.1 --master-port="$port" --nproc-per-node="$N" phase5/dist/dist_runner.py --fixture "$CACHE/$FIXTURE" --out "$output" --backend "$backend" "$@"
python phase5/dist/verify.py --fixture "$CACHE/$FIXTURE" --out "$output" --report "$reports/$FIXTURE-$backend.json"
