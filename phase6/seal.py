"""Seal and verify the Phase 6 research artifacts and their immutable historical dependency."""
import argparse
import json
from pathlib import Path
from baseline import sha,verify

HERE=Path(__file__).resolve().parent
MANIFEST=HERE/"sha256.json"
def files():
    return {str(f.relative_to(HERE)):sha(f) for f in sorted(HERE.rglob("*")) if f.is_file() and f!=MANIFEST}

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("action",choices=["create","check"]);arg=ap.parse_args()
    past=verify();table=files()
    if not json.loads((HERE/"results/audit.json").read_text())["passed"]:raise ValueError("Integrated verification incomplete")
    obj=dict(historical_phase5_manifest=past["phase5_manifest_sha256"],files=len(table),sha256=table)
    if arg.action=="create":
        if MANIFEST.exists():raise ValueError("Seal already exists")
        MANIFEST.write_text(json.dumps(obj,indent=2)+"\n")
    assert json.loads(MANIFEST.read_text())==obj
    print(len(table),"Phase 6 artifacts verified;",past["historical_files"],"historical artifacts verified. Seal SHA-256",sha(MANIFEST))
