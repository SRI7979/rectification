"""Paths and provenance for the algorithm experiments."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
P4=ROOT/"phase4"
sys.path.insert(0,str(P4))
from environment4 import read,save,filehash,locked
OUT=HERE/"results"
CACHE=Path.home()/"Library/Caches/rectification-phase5/algorithm-traces"
