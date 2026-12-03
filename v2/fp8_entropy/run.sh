#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
py=${PYTHON:-"$HOME/Library/Caches/errorledger-env/bin/python"}
exec /usr/bin/caffeinate -i /bin/sh -ec '"$1" -B capture.py && "$1" -B analyze.py && "$1" -B parity.py && "$1" -B report.py' sh "$py"
