"""Verify a random operator replay without treating test outputs as pretrained measurements."""
import json
from selection import HERE, ROOT, read, sha


def check(path):
    run=read(path/"complete.json")
    ident=read(path/"identity.json")
    assert ident["probe"] and run["identity"]==sha(path/"identity.json") and run["n"]==2 and run["targets"]==30
    assert all(sha(ROOT/k)==h for k,h in run["source"].items())
    fit=read(path/"calibration.json")
    assert fit["identity"]==ident and len(fit["weights"])==2 and all(sha(path/k)==h for k,h in fit["weights"].items())
    assert run["calibration_sha256"]==sha(path/"calibration.json")
    for f,h in run["article_files"].items():
        file=path/"articles"/f
        assert sha(file)==h
        r=read(file)
        assert r["native_exact"] and r["identity"]==run["identity"]
        assert r["calibration_sha256"]==run["calibration_sha256"]
        assert list(r["methods"])==["native",*run["methods"]]
        for arm,v in r["methods"].items():
            assert v["n"]==15 and v["routes"]==32 and v["max_endpoint_error"]==0.
            if arm=="native":continue
            returnsize=276 if arm=="fp8_fp8" else 16+256*int(arm[-1])//8+4*4
            assert v["return_bytes"]==returnsize*v["messages"]>0
            assert v["dispatch_bytes"]==276*v["messages"]+5*v["remote_slots"]
            assert bool(v["ledger_allocation"])==("cr" in arm)
    return dict(probe="publisher class with random reduced dimensions",articles=run["n"],
                targets=run["targets"],arms=len(run["methods"]),source_identity=run["identity"])


if __name__=="__main__":print(json.dumps(check(HERE/"probe"),indent=2))
