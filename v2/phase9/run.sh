#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
exec /usr/bin/caffeinate -i "${PYTHON:-$HOME/Library/Caches/errorledger-env/bin/python}" -B run9.py
