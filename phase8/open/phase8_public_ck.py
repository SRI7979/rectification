"""Verify public cache assets against the phase-specific SHA-256 inventory."""
import hashlib
import json
def verify_cache(root,model,cache):
    reg=json.loads((root/"phase8/design/checkpoints.json").read_text())[model]
    for name,entry in reg["verified_files"].items():
        with (cache/name).open("rb") as file:digest=hashlib.file_digest(file,"sha256").hexdigest()
        if digest!=entry["sha256"]:raise ValueError(f"SHA-256 mismatch: {name}")
    return reg
