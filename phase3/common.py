"""Shared paths, immutable inputs and the audited CPU runner."""
import sys
from pathlib import Path
import json
import os

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V1 = ROOT / "rectification_v1"
CACHE = Path(os.environ.get("RECT_CACHE", Path.home() / "Library/Caches/errorledger-olmoe"))
OUT = Path(os.environ.get("RECT_RUN", HERE / "results"))
sys.path.insert(0, str(V1))
import runner
from data import filehash
from method import Store, HEADER
from runner import save, seed_model

def read(path):
    return json.loads(Path(path).read_text())

def locked(path, obj):
    if path.exists():
        if read(path) != obj:
            raise ValueError(f"Evidence differs at {path}")
    else:
        save(path, obj)

def dev_items(start, stop, width):
    return [dict(x, ids=x["ids"][:width]) for x in read(V1/"results/dev_inputs.json")["items"][start:stop]]
