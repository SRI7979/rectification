"""Download pinned public inputs and stream the FP32 checkpoint into BF16 safetensors."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np
import requests

MODEL = "allenai/OLMoE-1B-7B-0125"
REV = "9b0c1aa87e34a20052389dce1f0cf01da783f654"
DATA_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
BASE = f"https://huggingface.co/{MODEL}/resolve/{REV}"
DATA_URL = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{DATA_REV}/wikitext-2-raw-v1/test-00000-of-00001.parquet"


def read_range(url, start, stop, size):
    # Including the range in the URL also distinguishes cached redirects.
    for attempt in range(6):
        try:
            r = requests.get(f"{url}?chunk={start}-{stop}", headers={"Range": f"bytes={start}-{stop-1}"}, timeout=(15, 120))
            r.raise_for_status()
            if r.headers.get("Content-Range") != f"bytes {start}-{stop-1}/{size}" or len(r.content) != stop-start:
                raise ValueError("Incomplete or incorrect byte range")
            return r.content
        except (requests.RequestException, ValueError):
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)


def convert(root, entry, workers):
    name, size, digest = entry["path"], entry["size"], entry["lfs"]["oid"]
    target = root / name
    if target.exists():
        return
    url = f"{BASE}/{name}"
    length = read_range(url, 0, 8, size)
    start = 8 + struct.unpack("<Q", length)[0]
    header = read_range(url, 8, start, size)
    checked = hashlib.sha256(length + header)
    specs = json.loads(header)
    for key, info in specs.items():
        if key != "__metadata__":
            assert info["dtype"] == "F32"
            info["dtype"] = "BF16"
            info["data_offsets"] = [n // 2 for n in info["data_offsets"]]
    h = json.dumps(specs, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    temp = target.with_suffix(".partial")
    chunk = 16 * 1024**2
    with temp.open("wb") as f, ThreadPoolExecutor(workers) as pool:
        f.write(struct.pack("<Q", len(h)) + h)
        pending = deque()
        offsets = iter(range(start, size, chunk))

        def enqueue():
            pos = next(offsets, None)
            if pos is not None:
                pending.append(pool.submit(read_range, url, pos, min(pos+chunk, size), size))

        for _ in range(workers):
            enqueue()
        while pending:
            buf = pending.popleft().result()
            enqueue()
            checked.update(buf)
            u = np.frombuffer(buf, dtype="<u4")
            # Finite pretrained F32 weights, round-to-nearest-even as in torch.bfloat16.
            if np.any((u & 0x7f800000) == 0x7f800000):
                raise ValueError("Non-finite checkpoint weight")
            f.write(((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype("<u2").tobytes())
    if checked.hexdigest() != digest:
        raise ValueError(f"Source checksum failed for {name}")
    temp.replace(target)
    print(f"{name} verified and converted", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    if args.workers < 1:
        p.error("workers must be positive")
    root = args.cache
    root.mkdir(exist_ok=True, parents=True)
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "model.safetensors.index.json", "test.parquet"):
        url = DATA_URL if name == "test.parquet" else f"{BASE}/{name}"
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        (root / name).write_bytes(r.content)
    r = requests.get(f"https://huggingface.co/api/models/{MODEL}/tree/{REV}", timeout=60)
    r.raise_for_status()
    for entry in r.json():
        if entry["path"].endswith(".safetensors"):
            convert(root, entry, args.workers)


if __name__ == "__main__":
    main()
