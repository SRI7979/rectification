import hashlib
import json
import os
import sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P4=ROOT/'phase4'
sys.path.insert(0,str(P4))
from environment4 import CACHE4,read,filehash,runner
from granite_prepare import CACHE as GRANITE
OUT=HERE/'results'

def write(p,data):
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(data,allow_nan=False,separators=(',',':'))+'\n')
    t.replace(p)
