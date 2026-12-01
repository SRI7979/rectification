"""Create an immutable Phase 7 manifest only at a recorded terminal stop, or verify an existing one."""
import argparse
import json
from pathlib import Path

from historical import HERE, ROOT, sha, verify

MANIFEST=HERE/"sha256.json"


def seal(action):
    ancestors=verify()
    freeze=HERE/"design/freeze.json"
    looks=sorted((HERE/"design/looks").glob("look*.json"))
    if not looks:raise ValueError("No registered combined look")
    last=json.loads(looks[-1].read_text())
    if not last["stop"]:raise ValueError("Local frontier evaluation is in progress")
    attestation=HERE/"design/attestations"/f"through{last['n']:05d}.json"
    required=[attestation,HERE/"REPORT.md",HERE/"design/REPORT.md",HERE/"frontier/REPORT.md",HERE/"deepseek/REPORT.md",
              HERE/"frontier/results/descriptive.json",HERE/"audit.json"]
    if last["outcome"]=="FAIL":required.extend(HERE/p for p in
        ("integer/REPORT.md","mechanism/REPORT.md","cuda/REPORT.md","references/REPORT.md","paper/Every_Bit_Counts.md","paper/claims.md"))
    missing=[f for f in required if not f.is_file()]
    if missing:raise ValueError(f"Incomplete artifact set: {missing}")
    receipt=json.loads((HERE/"audit.json").read_text())
    assert receipt["verified"] and receipt["decision_sha256"]==sha(looks[-1]) and receipt["historical"]==ancestors
    actual={str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob("*")) if p.is_file() and p!=MANIFEST}
    if any(k.endswith((".tmp",".pyc")) or "__pycache__/" in k for k in actual):raise ValueError("Temporary output in release")
    obj=dict(historical=ancestors,design_sha256=sha(freeze),decision_sha256=sha(looks[-1]),
             wp1=last["outcome"],files=len(actual),sha256=actual)
    if action=="create":
        with MANIFEST.open("x") as f:json.dump(obj,f,indent=2);f.write("\n")
    assert json.loads(MANIFEST.read_text())==obj
    return dict(action=action,phase7_files=len(actual),phase7_sha256=sha(MANIFEST),**ancestors)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("create","check"))
    print(json.dumps(seal(p.parse_args().action),indent=2))
