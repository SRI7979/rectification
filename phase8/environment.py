"""Capture the local runtime and exact preregistered checkpoints without reading outcomes."""
from importlib.metadata import version
from pathlib import Path
import platform
import subprocess
import sys
H=Path(__file__).resolve().parent;sys.path.insert(0,str(H/"design"))
from io8 import read,sha,lock
def main():
    lock(H/"environment.json",dict(system=platform.system(),macOS=platform.mac_ver()[0],architecture=platform.machine(),
         hardware=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
         memory_bytes=int(subprocess.check_output(["sysctl","-n","hw.memsize"])),python=sys.version,
         packages={k:version(k) for k in ("torch","transformers","numpy","tokenizers","safetensors","mpmath","matplotlib","pyarrow","huggingface_hub","requests")},
         checkpoints=sha(H/"design/checkpoints.json"),quality="CPU BF16 weights and dynamic expert routing, eight contiguous virtual owners",
         confirmation="batch size 8, 2 processes per model, 2 Torch threads each",
         robustness="one article and one model per independent forward",
         latency="Apple M4 GPU two-leg packet encode/decode and reconstruction; no inter-GPU network",
         hired_compute=False))
if __name__=="__main__":main()
