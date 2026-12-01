"""Run at most two disjoint CPU workers against one checkpoint and one frozen article panel."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1,2), default=2)
    config, scorer = parser.parse_known_args()
    if set(scorer) & {"--start","--end","--first","--last","--stride"}:
        parser.error("The pool allocates disjoint batch ranges. For explicit ranges call run.py.")
    if not scorer:
        parser.error("Pass the model, stage, panel, methods and output for run.py")
    env = os.environ | {"PYTHONDONTWRITEBYTECODE":"1", "TOKENIZERS_PARALLELISM":"false",
                        "OMP_NUM_THREADS":"2", "OPENBLAS_NUM_THREADS":"1", "GRANITE_THREADS":"2"}
    common = [sys.executable,"-B",str(HERE/"run.py"),*scorer,"--stride",str(config.workers)]
    jobs=[]
    try:
        for i in range(config.workers):
            command = [*common,"--start",str(i)]
            jobs.append(subprocess.Popen(command,env=env))
        while jobs:
            for process in list(jobs):
                rc = process.poll()
                if rc is None:
                    continue
                if rc:
                    raise SystemExit(f"Scoring worker {process.pid} failed with status {rc}")
                jobs.remove(process)
            if jobs:
                time.sleep(1)
    finally:
        for child in jobs:
            if child.poll() is None:
                child.terminate()
        for child in jobs:
            child.wait()


if __name__=="__main__":
    main()
