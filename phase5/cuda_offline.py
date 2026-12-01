"""Cross-compile the frozen CUDA kernels to SM80 PTX. No NVIDIA device required."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import llvmlite
from llvmlite import binding as llvm
from cuda_codec import HERE,SOURCE,SPECS

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--clang",default=os.environ.get("CXX","clang++"))
    parser.add_argument("--ptx-dir",type=Path,help="Optional path for generated PTX modules.")
    parser.add_argument("--output",type=Path,default=HERE/"cuda_results"/"offline_build.json")
    args=parser.parse_args()
    llvm.initialize_all_targets(); llvm.initialize_all_asmprinters()
    arch="sm_80"
    tm=llvm.Target.from_triple("nvptx64-nvidia-cuda").create_target_machine(cpu=arch,features="+ptx70")
    flags=["-x","cuda","--cuda-device-only","-nocudainc","-nocudalib","--cuda-gpu-arch="+arch,
           "-std=c++17","-ffp-contract=off","-O2","-D__device__=__attribute__((device))",
           "-D__forceinline__=inline __attribute__((always_inline))","-D__global__=__attribute__((global))",
           "-D__shared__=__attribute__((shared))","-S","-emit-llvm"]
    results={}
    groups=sorted(set((s.family,s.banks) for s in SPECS.values()))
    for family,banks in groups:
        name=f"fmt{family}_banks{banks}"
        with tempfile.TemporaryDirectory() as temp:
            ir=Path(temp)/"device.ll"
            subprocess.run([args.clang,*flags,f"-DRECT_FORMAT={family}",f"-DRECT_BANKS={banks}",
                            str(SOURCE),"-o",str(ir)],check=True)
            mod=llvm.parse_assembly(ir.read_text());mod.verify()
            ptx=tm.emit_assembly(mod)
        entries=re.findall(r"\.visible\s+\.entry\s+(\w+)",ptx)
        assert set(entries)=={"encode_returns","combine_returns","decode_returns"},(name,entries)
        assert ".target sm_80" in ptx and ".version 7.0" in ptx
        results[name]=dict(bytes=len(ptx.encode()),sha256=hashlib.sha256(ptx.encode()).hexdigest(),entries=entries,
                           candidates=[k for k,s in SPECS.items() if (s.family,s.banks)==(family,banks)])
        if args.ptx_dir:
            args.ptx_dir.mkdir(parents=True,exist_ok=True);(args.ptx_dir/(name+".ptx")).write_text(ptx)
    record=dict(evidence="Offline compilation only, without CUDA driver launch or timing.",
                source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                clang=subprocess.check_output([args.clang,"--version"],text=True).splitlines()[0],
                llvmlite=llvmlite.__version__,llvm=llvm.llvm_version_info,arch=arch,flags=flags,modules=results)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(record,indent=2)+"\n")
    print(f"{len(results)} CUDA specializations / {sum(len(v['entries']) for v in results.values())} PTX entries compiled for {arch}")

if __name__=="__main__":main()
