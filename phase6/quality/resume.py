"""Continue fixed, disjoint confirmation shards and verify the final analysis."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import gettempdir

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = Path(gettempdir()) / ("rect6-quality-" + hashlib.sha256(str(ROOT).encode()).hexdigest()[:12])
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
           OMP_NUM_THREADS="2", GRANITE_THREADS="1", OPENBLAS_NUM_THREADS="1")

def read(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def confirm(model, plan, freeze_path):
    src = HERE / "results" / model / "confirmation_inputs.json"
    manifest = read(src)
    assert manifest["freeze"] == sha(freeze_path) and len(manifest["items"]) == plan["n"]
    out = src.parent / "confirmation"
    batches = plan["n"] // 8
    assert batches * 8 == plan["n"]
    for f in sorted(out.glob("batch*.json")):
        record = read(f)
        a = record["name"]; b = int(f.name[5:8])
        assert record["inputs_sha256"] == sha(src) and record["arm"] == plan["configs"][a]
        assert [r["id"] for r in record["rows"]] == [r["id"] for r in manifest["items"][b*8:b*8+8]]
        assert all(sha(HERE / name) == checksum for name, checksum in record["implementation"].items())
    split = (batches + 1) // 2
    workers = []
    threads = "2" if model == "olmoe" else "1"
    for start, end in [(0, split), (split, batches)]:
        if all((out / f"batch{j:03}-{a}.json").exists() for j in range(start,end) for a in plan["arms"]):
            continue
        with (CACHE / f"{model}-{start}.log").open("ab") as log:
            cmd = [sys.executable, "-B", str(HERE/"historical_control.py"), model,
                   "confirmation", "--threads", threads, "--start", str(start), "--end", str(end)]
            workers.append(subprocess.Popen(cmd, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT))
    statuses = [p.wait() for p in workers]
    if any(statuses):
        raise RuntimeError((model, statuses, CACHE))
    for j in range(batches):
        assert all((out / f"batch{j:03}-{a}.json").exists() for a in plan["arms"])

def main():
    CACHE.mkdir(exist_ok=True)
    with (CACHE / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        freeze=HERE/"results/freeze.json"
        plan=read(freeze)
        for m in ("olmoe","granite"):
            confirm(m,plan["models"][m],freeze)
        for script in ("results_quality.py","audit_quality.py"):
            subprocess.run([sys.executable,"-B",str(HERE/script)], cwd=ROOT, env=ENV, check=True)

def release_local_job():
    # launchctl submit is durable across an IDE interruption and uses KeepAlive.
    # Remove only this process's one-shot research job once its audit is on disk.
    if sys.platform!="darwin" or os.getppid()!=1:
        return
    jobs=subprocess.check_output(["/bin/launchctl","list"],text=True)
    for line in jobs.splitlines():
        fields=line.split()
        if len(fields)==3 and fields[0]==str(os.getpid()) and fields[2].startswith("org.rectification.phase6.quality."):
            subprocess.run(["/bin/launchctl","remove",fields[2]],check=True)
            break


if __name__=="__main__":
    main()
    release_local_job()
