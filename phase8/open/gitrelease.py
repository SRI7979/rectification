"""Create a locally cloneable, one-commit open research repository from the source export."""
import argparse
from pathlib import Path
import os
import subprocess
import tempfile
import zipfile
from bundle import build
def release(out):
    out=out.resolve();out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rectification-export-") as d:
        root=Path(d)/"src";root.mkdir()
        src=Path(d)/"src.zip";build(src)
        with zipfile.ZipFile(src) as z:z.extractall(root)
        env=os.environ|dict(GIT_AUTHOR_NAME="Rectification contributors",GIT_COMMITTER_NAME="Rectification contributors",
            GIT_AUTHOR_EMAIL="research@rectification.invalid",GIT_COMMITTER_EMAIL="research@rectification.invalid",
            GIT_AUTHOR_DATE="2026-11-30T00:00:00Z",GIT_COMMITTER_DATE="2026-11-30T00:00:00Z")
        def git(*cmd,cwd=root):
            return subprocess.check_output(["git","-c","core.autocrlf=false","-c","commit.gpgsign=false",*cmd],cwd=cwd,env=env,text=True).strip()
        git("init","-q","-b","main");git("add","--all");git("commit","-qm","Release the frozen Rectification V1.5 Phase 8 research record")
        git("tag","v1.5-phase8")
        temp=out.with_suffix(".partial.bundle");git("bundle","create",str(temp),"--all");git("bundle","verify",str(temp));temp.replace(out)
        clone=Path(d)/"verified-clone";git("clone","-q",str(out),str(clone));assert git("status","--porcelain",cwd=clone)==""
        print(git("rev-parse","HEAD",cwd=clone),git("ls-files",cwd=clone).count("\n")+1,str(out))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("output",type=Path);release(ap.parse_args().output)
