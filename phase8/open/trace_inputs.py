"""Regenerate and digest-check the historical calibration and development capture tensors."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

H=Path(__file__).resolve().parents[1]
ROOT=H.parent
sys.path.insert(0,str(ROOT/"phase5/algorithms"))
CACHE=Path.home()/"Library/Caches"


def path(model,split,layer):
    folder=(CACHE/"rectification-phase4/pairs/dev/batch00" if (model,split)==("olmoe","dev")
            else CACHE/"rectification-phase5/algorithm-traces"/model/split)
    return folder/f"{layer:02}.safetensors"


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def inventory(model):
    expected={}
    for layer in range(16 if model=="olmoe" else 24):
        info=json.loads((H/"schedules/results"/model/f"layer{layer:02}.json").read_text())
        for split in ("fit","dev"):expected[split,layer]=info[split]["archive_sha256"]
    return expected


def generate(model,needed,stage):
    import fit
    generated={}
    if model=="olmoe":
        import prediction_capture as capture
        import prediction_fit
        raw=stage/"raw"
        # If only thinned FIT files are missing, the full historical FIT archive can
        # supply them directly. load_pairs verifies every source tensor's manifest hash.
        cached=Path(capture.TRACE)
        shards=sorted((cached/"fit").glob("batch*/manifest.json"))
        reuse=all(s=="fit" for s,_ in needed) and len(shards)==4 and all(
            (p.parent/f"{l:02}.safetensors").is_file() for _,l in needed for p in shards)
        if reuse:raw=cached
        else:
            # A missing file in an old completed capture directory must be recoverable
            # without removing the old commit marker or mutating a surviving fixture.
            with (patch.object(capture,"TRACE",raw),patch.object(capture,"RESULT",stage/"logs"),
                  patch.object(sys,"argv",[str(capture.__file__),"--source",str(ROOT/"phase4/results")])):
                capture.main()
        with patch.object(prediction_fit,"TRACE",raw):
            for split,l in needed:
                if split=="dev":
                    output=raw/"dev/batch00"/f"{l:02}.safetensors"
                else:
                    output=stage/"thin"/f"{l:02}.safetensors"
                    fit.stash(output,fit.thin(fit.load_pairs("fit",l)))
                generated[split,l]=output
    else:
        template=ROOT/"phase4/granite_results/checkpoint.json"
        with (patch.object(fit,"fitlayer",lambda *args:{}),patch.object(fit,"weightpath",lambda *args:template),
              patch.object(fit,"OUT",stage/"logs"),patch.object(fit,"CACHE",stage/"tensors")):
            fit.main(model)
        for split,l in needed:generated[split,l]=stage/"tensors"/model/split/f"{l:02}.safetensors"
    return generated


def install(model,expected):
    needed=[]
    for key,ref in expected.items():
        target=path(model,*key)
        if not target.exists():needed.append(key)
        elif sha(target)!=ref:raise ValueError(f"Existing capture differs: {target}")
    if needed:
        CACHE.mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(prefix="phase8-traces-",dir=CACHE) as tmp:
            generated=generate(model,needed,Path(tmp))
            if set(generated)!=set(needed):raise ValueError("Incomplete capture replay")
            for key,source in generated.items():
                if sha(source)!=expected[key]:raise ValueError(f"Capture replay differs for {model} {key}")
            for key,source in generated.items():
                target=path(model,*key)
                target.parent.mkdir(exist_ok=True,parents=True)
                # Destination may be on another volume. Publish a complete file atomically,
                # and respect an independently completed matching capture.
                with tempfile.TemporaryDirectory(dir=target.parent) as local:
                    name=Path(local)/"capture.safetensors"
                    shutil.copyfile(source,name)
                    try:os.link(name,target)
                    except FileExistsError:
                        if sha(target)!=expected[key]:raise ValueError(f"Conflicting concurrent capture: {target}")
    print(model,len(expected),"capture files match recorded digests")


def main():
    ap=argparse.ArgumentParser();ap.add_argument("model",choices=["olmoe","granite"]);model=ap.parse_args().model
    install(model,inventory(model))


if __name__=="__main__":main()
