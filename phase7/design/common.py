"""Immutable Phase 7 article inputs and research design utilities."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = Path.home() / "Library/Caches"
MODELS = ("olmoe", "granite")
BASE = ["bf16_grouped", "fp8_fp8"]
FACTORS = ("ordinary", "cr", "pred", "pred_cr")
RATES = (4, 3)
ALL = BASE + [f"fp8_{f}{b}" for b in RATES for f in FACTORS]
MARGIN = math.log(1.005)
ALPHA = .05 / 8
SOURCE_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
SHARDS = ["74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212", "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720"]


def read(p):
    return json.loads(Path(p).read_text())


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def locked(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        if read(p) != obj:
            raise RuntimeError(f"Immutable file has different content: {p}")
        return
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    with p.open("x") as f:
        f.write(data)


def fixed_files():
    return {str(p.relative_to(ROOT)):sha(p) for p in [HERE/"PROTOCOL.md", HERE/"common.py", HERE/"power.py", HERE/"sample.py", HERE/"infer.py", HERE/"freeze.py", ROOT/"phase7/integer/PROTOCOL.md"]}
