"""Phase 9 calibration uses the same packet tap with a distinct article source and output."""
import sys,json
from pathlib import Path
from unittest.mock import patch
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'fp8_entropy'))
import capture
def main():
    docs=json.loads((H/'cal.json').read_text())
    from types import SimpleNamespace
    # The capture helper reads its document list from ROOT/phase8/codec/dev/articles.json.
    # Redirect this single input through a local mirror; model modules retain real checkpoint paths.
    p=H/'calibration_input/phase8/codec/dev/articles.json'
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(dict(items=docs)))
    with patch.object(capture,'ROOT',H/'calibration_input'),patch.object(capture,'HERE',H):
        for m in ('olmoe','granite'):capture.run(m)
if __name__=='__main__':main()
