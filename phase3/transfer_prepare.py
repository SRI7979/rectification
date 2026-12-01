"""Stage the publisher's original September BF16 shards in a separate cache."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import os
import shutil
import sys

import requests

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent / "olmoe"))
from prepare import read_range

MODEL = "allenai/OLMoE-1B-7B-0924"
REV = "6d84c48581ece794365f2b8e9cfb043c68ade9c5"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REV}"
CACHE = Path.home() / "Library/Caches/rectification-olmoe-0924"
DEST = Path(os.environ.get("RECT_TRANSFER", HERE / "transfer_results"))
CONFIG = {"config.json", "tokenizer.json", "tokenizer_config.json",
          "special_tokens_map.json", "model.safetensors.index.json"}
BLOCK = 8 * 1024 * 1024


def digest(path):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd, "sha256").hexdigest()


def get(url):
    response = requests.get(url, timeout=(15, 120))
    response.raise_for_status()
    return response


def download_shard(target, size, sha, workers):
    if target.exists():
        if target.stat().st_size != size or digest(target) != sha:
            raise ValueError(f"Invalid completed shard {target.name}")
        return
    partial = target.with_suffix(".partial")
    start = partial.stat().st_size if partial.exists() else 0
    if start > size or (start % BLOCK and start != size):
        raise ValueError(f"Incomplete range boundary in {partial}")
    url = f"{BASE}/{target.name}"
    with ThreadPoolExecutor(workers) as pool, partial.open("ab") as fd:
        offsets = iter(range(start, size, BLOCK))
        pending = deque()
        def enqueue():
            pos = next(offsets, None)
            if pos is not None:
                pending.append(pool.submit(read_range, url, pos, min(pos + BLOCK, size), size))
        for _ in range(workers):
            enqueue()
        while pending:
            fd.write(pending.popleft().result())
            enqueue()
    if digest(partial) != sha:
        raise ValueError(f"SHA-256 mismatch for {target.name}")
    partial.replace(target)
    print("Verified", target.name, flush=True)


def stage(cache, workers):
    if workers < 1:
        raise ValueError("workers must be positive")
    cache.mkdir(parents=True, exist_ok=True)
    rows = get(f"https://huggingface.co/api/models/{MODEL}/tree/{REV}").json()
    shards = [r for r in rows if r["path"].endswith(".safetensors")]
    small = [r for r in rows if r["path"] in CONFIG]
    if len(shards) != 3 or {r["path"] for r in small} != CONFIG:
        raise ValueError("Unexpected pinned artifact listing")
    required = sum(r["size"] for r in shards if not (cache / r["path"]).exists())
    required -= sum(p.stat().st_size for p in cache.glob("model-*.partial"))
    if shutil.disk_usage(cache).free < required + 2**30:
        raise OSError("Insufficient space for original BF16 shards and staging headroom")
    files = {}
    for r in small:
        p = cache / r["path"]
        data = p.read_bytes() if p.exists() else get(f"{BASE}/{p.name}").content
        blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if blob != r["oid"]:
            raise ValueError(f"Git blob digest mismatch for {p}")
        if not p.exists():
            tmp = p.with_suffix(".partial")
            tmp.write_bytes(data)
            tmp.replace(p)
        files[p.name] = {"bytes": len(data), "git_blob": blob, "sha256": hashlib.sha256(data).hexdigest()}
    for r in sorted(shards, key=lambda item: item["path"]):
        name = r["path"]
        sha = r["lfs"]["oid"]
        download_shard(cache / name, r["size"], sha, workers)
        files[name] = {"bytes": r["size"], "publisher_sha256": sha, "sha256": sha}
    data = {"model": MODEL, "revision": REV, "files": files}
    dest = DEST / "checkpoint.json"
    if dest.exists() and json.loads(dest.read_text()) != data:
        raise ValueError("Existing manifest differs")
    if not dest.exists():
        DEST.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    stage(args.cache, args.workers)
