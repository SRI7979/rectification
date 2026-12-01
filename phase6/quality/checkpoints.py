"""Verify the external BF16 shard caches against the sealed project manifests."""
import argparse
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def digest(path):
    with path.open("rb") as stream:
        # Read-only, sequential verification. On macOS ask the OS to avoid filling
        # the file cache while the same machine serves active model forwards.
        import fcntl
        if hasattr(fcntl,"F_NOCACHE"):
            fcntl.fcntl(stream.fileno(),fcntl.F_NOCACHE,1)
        return hashlib.file_digest(stream,"sha256").hexdigest()


def verify(model,cache):
    manifest=ROOT/("olmoe/results/manifest.json" if model=="olmoe" else "phase4/granite_results/checkpoint.json")
    metadata=json.loads(manifest.read_text())
    if model=="olmoe":
        hashes={k:v for k,v in metadata["input_file_sha256"].items() if not k.endswith(".parquet")}
    else:
        hashes={k:v.get("bf16_sha256",v.get("sha256")) for k,v in metadata["files"].items()}
    index=json.loads((cache/"model.safetensors.index.json").read_text())
    assert set(index["weight_map"].values())<=set(hashes)
    rows={}
    for name,value in sorted(hashes.items()):
        file=cache/name
        actual=digest(file)
        if actual!=value:
            raise ValueError(f"Checkpoint hash mismatch on {name}")
        rows[name]=dict(sha256=actual,bytes=file.stat().st_size)
    return dict(model=model,revision=metadata["revision"],sealed_source=digest(manifest),verified_files=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--olmoe",type=Path,default=Path.home()/"Library/Caches/errorledger-olmoe")
    parser.add_argument("--granite",type=Path,default=Path.home()/"Library/Caches/rectification-granite-1b")
    args=parser.parse_args()
    result={m:verify(m,getattr(args,m)) for m in ("olmoe","granite")}
    dest=HERE/"results/checkpoints.json"
    if dest.exists() and json.loads(dest.read_text())!=result:raise ValueError("Different existing record")
    dest.write_text(json.dumps(result,indent=2)+"\n")
    print({m:(len(v["verified_files"]),v["revision"]) for m,v in result.items()})
