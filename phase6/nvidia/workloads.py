"""Build portable timing prompts from the sealed calibration split."""
import hashlib
import json
import os
from pathlib import Path
import sys

import pyarrow.parquet as pq
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase4"))
from documents4 import articles


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    spec = ROOT / "phase4/results/fit.json"
    fit = json.loads(spec.read_text())
    cache = Path(os.environ.get("RECT_CACHE", Path.home() / "Library/Caches/errorledger-olmoe"))
    granite = Path(os.environ.get("GRANITE_CACHE", Path.home() / "Library/Caches/rectification-granite-1b"))
    corpus = cache / "phase4-wiki-train.parquet"
    assert sha(corpus) == fit["source_sha256"]
    texts = articles(pq.read_table(corpus)["text"].to_pylist())
    tokens = {k: AutoTokenizer.from_pretrained(d, local_files_only=True) for k, d in [("olmoe", cache), ("granite", granite)]}
    items = []
    for row in fit["items"][:40]:
        article = row["cluster"]
        text = texts[article][:1200]
        counts = {k: len(tok(text, add_special_tokens=False)["input_ids"]) for k, tok in tokens.items()}
        assert min(counts.values()) >= 65
        items.append(dict(id=row["id"]+"-prefix", cluster=article, text=text, token_counts=counts))
    assert len({r["cluster"] for r in items}) == 40
    obj = dict(scope="Engineering timing prompts only. Prefixes from existing Phase 4 calibration articles.", fit_sha256=sha(spec), source_sha256=sha(corpus), revision=fit["revision"], items=items)
    serialized = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    out = HERE / "workloads.json"
    if out.exists() and out.read_text() != serialized:
        raise ValueError("Workload inputs differ from the published artifact")
    out.write_text(serialized)
    print(len(items), sha(out))


if __name__ == "__main__":
    main()
