"""Make or validate a restorable read-only copy of the complete pre-Phase-3 baseline."""
import hashlib
import json
from pathlib import Path
import zipfile
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def main():
    files=json.loads((HERE/"baseline.sha256.json").read_text())
    path=HERE/"baseline.zip"
    if not path.exists():
        tmp=path.with_suffix(".partial")
        with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for name,h in files.items():
                b=(ROOT/name).read_bytes()
                if hashlib.sha256(b).hexdigest()!=h:raise ValueError(name)
                info=zipfile.ZipInfo(name,(1980,1,1,0,0,0))
                info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100444<<16
                z.writestr(info,b)
        tmp.replace(path);path.chmod(0o444)
    with zipfile.ZipFile(path) as z:
        assert set(z.namelist())==set(files) and len(z.infolist())==len(files)
        for name,h in files.items():assert hashlib.sha256(z.read(name)).hexdigest()==h
    print(len(files),"verified baseline archive members")
if __name__=="__main__":main()
