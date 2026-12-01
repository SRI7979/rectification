"""Check the source of every additional code-corpus excerpt against the pinned public release."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import sys
import urllib.request
H=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(H/"design"))
from io8 import lock
def main():
    entry=json.loads((H/"design/code.json").read_text())
    def one(it):
        name,digest=it;url=f"https://raw.githubusercontent.com/python/cpython/v3.12.14/Lib/{name}"
        req=urllib.request.Request(url,headers={"User-Agent":"Rectification-academic-source-audit/1"})
        with urllib.request.urlopen(req,timeout=60) as resp:data=resp.read()
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError(name)
        return name,dict(url=url,sha256=digest,bytes=len(data))
    with ThreadPoolExecutor(max_workers=4) as pool:files=dict(pool.map(one,entry["sources"].items()))
    lock(H/"open/code_sources.json",files)
if __name__=="__main__":main()
