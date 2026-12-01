"""Offline audit of the registered gate, wire records, calibration/probe and scientific evidence."""
import argparse
import ast
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
import sys

from historical import HERE, ROOT, sha, verify as ancestors


def read(path):return json.loads(Path(path).read_text())


def run(path,*args):
    return subprocess.run([sys.executable,"-B",str(HERE/path),*args],cwd=ROOT,
                          env=os.environ|dict(PYTHONDONTWRITEBYTECODE="1"),check=True,capture_output=True,text=True).stdout


def audit():
    old=ancestors()
    f=read(HERE/"design/freeze.json")
    assert f["seal_phase6"]==old["phase6_manifest"]
    fid=sha(HERE/"design/freeze.json")
    assert fid=="9793de556ef8f88f6c6b60ca7c98e6827e16d7f3d38fd779b3223051602b29d6"
    assert all(sha(ROOT/k)==v for k,v in (f["design"]|f["wp1_scorer"]).items())
    for name,binding in [("panel","panel_sha256"),("panel_deepseek","replication_panel_sha256"),("panel_wp4","wp4_panel_sha256"),("power","power_sha256")]:
        assert sha(HERE/"design"/(name+".json"))==f[binding]
    supplement=read(HERE/"design/wp4_supplement.json")
    assert supplement["base_freeze_sha256"]==fid and not supplement["available_joint_looks"]
    assert supplement["supplement_sha256"]==sha(HERE/"design/WP4_SCHEDULE.md")
    for p in HERE.rglob("*.py"):ast.parse(p.read_text(),filename=str(p))
    for doc in HERE.rglob("*.md"):
        for href in re.findall(r'\]\(([^)\s]+)\)',doc.read_text()):
            if not href.startswith(("https://","http://","#")):
                assert (doc.parent/href.split("#")[0]).exists(),(doc,href)
    for src in ["deepseek/check_probe.py","deepseek/test_analysis.py"]:
        run(src)
    looks=sorted((HERE/"design/looks").glob("look*.json"))
    if not looks or not read(looks[-1])["stop"]:raise RuntimeError("Scientific evaluation is in progress")
    d=read(looks[-1]);a=read(HERE/"design/attestations"/f"through{d['n']:05d}.json")
    assert a["source"]==sha(HERE/"design/attest.py")
    assert json.loads(run("design/attest.py"))==a["checks"]
    desc=read(HERE/"frontier/results/descriptive.json");digest=sha(looks[-1])
    assert desc["decision_sha256"]==digest
    assert all(s["n"]==64 and len(s["methods"])==10 for s in desc["studies"].values())
    assert set(desc["studies"])=={"granite","olmoe"}
    checks=["historical exact contents and membership","preregistration, all source panels and checksums",
            "independent statistical reconstruction","random DeepSeek operator records and scoring fixtures",
            "all Python syntax and repository Markdown targets"]
    if d["outcome"]=="FAIL":
        run("frontier/finalists.py")
        checks.append("paired five-arm finalist outcomes and byte reconstruction")
        assert json.loads(run("integer/verify.py"))==read(HERE/"integer/results/audit.json")
        sys.path.insert(0,str(HERE/"mechanism"))
        import squeeze
        ref=read(HERE/"mechanism/squeeze.json")
        for m in ("granite","olmoe"):
            for s in ("history","matched","wp1"):
                n,y,e,r,route,dmg,used=squeeze.assemble(m,s)
                reproduced=squeeze.summary(n,y,e,r,route,dmg,s)
                assert ref["results"][m][s]==reproduced
                assert all(ref["inputs"][k]==v for k,v in used.items())
        assert json.loads(run("mechanism/check_mismatch.py"))["verified"]
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"cuda.json"
            run("cuda/verify.py","--host",str(HERE/"cuda/host.json"),"--golden-check",str(HERE/"cuda/golden_host.json"),"--output",str(output))
            assert read(output)==read(HERE/"cuda/audit.json")
        rem=read(HERE/"cuda/remaining.json")
        assert rem["source"]==sha(HERE/"cuda/failures.py") and rem["screen"]==sha(HERE/"cuda/host.json")
        host=read(HERE/"cuda/host.json")
        for model,items in rem["remaining"].items():
            assert {item["arm"] for item in items}==set(host["results"][model]["rejected"])
            for item in items:
                for row in item["detail"]["rows"]:
                    if row["wire_differences"]:
                        assert row["first_wire_differences"] and row["nonidentical_prestate_rows"]>0
        history=read(HERE/"cuda/history_probe.json")
        assert history["source"]==sha(HERE/"cuda/history_probe.py") and history["remaining_sha256"]==sha(HERE/"cuda/remaining.json")
        for cases in history["cases"].values():
            for c in cases:
                assert c["identical_first_packets"] and c["compiled_bank_reproduced_by_reference_q8_using_compiled_local_decode"]
                assert c["compiled_with_reference_history_vs_reference_wire_differences"]==c["reference_with_compiled_history_vs_compiled_wire_differences"]==0
        mis=read(HERE/"mechanism/mismatch.json")
        assert mis["source"]==sha(HERE/"mechanism/mismatch.py")
        for row in mis["articles"]:
            c=row["ce"]
            assert abs(c["loss_injected"]-c["loss_original"]-c["linear"]-c["kl"])<1e-7
        checks.extend(["integer endpoint and latency audit","three-rate paired fits, empirical energy and matched data",
                       "per-article exact mismatch identity and paired layer trajectory","host-translated CUDA cases, pinned fixture and compiler audit"])
    return dict(verified=True,wp1=d["outcome"],registered_looks=[read(p)["n"] for p in looks],
                decision_sha256=digest,design_sha256=fid,historical=old,checks=checks)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--record",action="store_true");args=p.parse_args()
    receipt=audit()
    if args.record:
        dest=HERE/"audit.json"
        if dest.exists():assert read(dest)==receipt
        else:
            with dest.open("x") as f:json.dump(receipt,f,indent=2);f.write("\n")
    print(json.dumps(receipt,indent=2))
