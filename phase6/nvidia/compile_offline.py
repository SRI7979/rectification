"""Generate device IR and PTX for the new high-rate codec families without a GPU."""
import argparse,json,subprocess,tempfile,re,hashlib
from pathlib import Path
from device_codec import HERE,MODES,source,flags,build_id
from llvmlite import binding as llvm
def main():
    a=argparse.ArgumentParser();a.add_argument('--output',type=Path,default=HERE/'offline.json');v=a.parse_args()
    llvm.initialize_all_targets();llvm.initialize_all_asmprinters();out=[]
    groups=sorted(set((cfg.bits,cfg.group,cfg.rotation,cfg.history,cfg.symmetric) for cfg in MODES.values()))
    for b,g,r,banks,sym in groups:
        cfg=next(x for x in MODES.values() if (x.bits,x.group,x.rotation,x.history,x.symmetric)==(b,g,r,banks,sym))
        text=source(cfg)
        for arch,feature in [('sm_80','+ptx70'),('sm_90','+ptx80')]:
            with tempfile.TemporaryDirectory() as td:
                p=Path(td);(p/'device.cu').write_text(text)
                cmd=['clang++','-x','cuda','--cuda-device-only','-nocudainc','-nocudalib','--cuda-gpu-arch='+arch,'-std=c++17','-ffp-contract=off','-O2',
                     '-D__device__=__attribute__((device))','-D__forceinline__=inline __attribute__((always_inline))','-D__global__=__attribute__((global))',
                     '-D__shared__=__attribute__((shared))','-S','-emit-llvm',*flags(cfg),str(p/'device.cu'),'-o',str(p/'ir.ll')]
                subprocess.run(cmd,check=True);mod=llvm.parse_assembly((p/'ir.ll').read_text());mod.verify()
                tm=llvm.Target.from_triple('nvptx64-nvidia-cuda').create_target_machine(cpu=arch,features=feature);ptx=tm.emit_assembly(mod)
                entry=re.findall(r'\.visible\s+\.entry\s+(\w+)',ptx)
                assert set(entry)=={'encode_returns','decode_returns','combine_returns'} and '.target '+arch in ptx
                out.append(dict(sm=arch,bits=b,group=g,history=banks,rot=r,source=hashlib.sha256(text.encode()).hexdigest(),
                    ptx=hashlib.sha256(ptx.encode()).hexdigest(),bytes=len(ptx),entries=entry))
    v.output.write_text(json.dumps(dict(scope='Offline compilation, no device launch',source=build_id(),llvm=llvm.llvm_version_info,
        clang=subprocess.check_output(['clang++','--version'],text=True).splitlines()[0],modules=out),indent=2)+'\n')
if __name__=='__main__':main()
