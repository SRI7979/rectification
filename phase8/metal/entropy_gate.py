"""Fully integrated, paired E2 vs the same FP8 dispatch and fitted predictive return, on every layer."""
from rans import *
import importlib.util
fixed_path=ROOT/"phase8/schedules/fixed.py"
_loader=importlib.util.spec_from_file_location("entropy8_scalar",fixed_path)
scalar=importlib.util.module_from_spec(_loader);sys.modules[_loader.name]=scalar;_loader.loader.exec_module(scalar)

class Fixed:
    def __init__(self,c,lib,rlib,cal):
        self.base=p=Program(c,baselines(c.model)["fp8_pred4"][c.layer],lib)
        self.c,self.lib,self.rlib=c,lib,rlib
        self.step=float(cal["fixed_step"])
        self.freq,self.start,self.lut=table(np.asarray(cal["freq"],dtype=np.uint16))
        self.nib,self.unpacked=(alloc((c.n,c.d//2),torch.uint8) for _ in range(2))
        self.meta=alloc(c.n*16,torch.uint8)
        self.scratch,self.wire=(alloc(c.n*(2*c.d+k),torch.uint8) for k in (4,28))
        self.lengths,self.stride,self.ends,self.valid=(alloc(c.n,torch.int32) for _ in range(4))
    def run(self):
        p,c,lib=self.base,self.c,self.lib
        lib.operand8(c.gpu_h,p.dispatch.plan,p.x,c.d,**p.grid)
        p.dispatch.pack(p.x);dx=p.dispatch.decode()
        lib.read_fields8(p.dispatch.plan,p.dispatch.wire,p.side_ids,p.side_gates,threads=c.n)
        p.mirror.pack(p.x);mx=p.mirror.decode()
        sp=p.sender.run(dx,p.side_ids,p.side_gates);hp=p.owner.run(mx,c.gpu_ids,c.gpu_gates)
        lib.innovation8(c.gpu_y,sp,p.history,p.scales,p.ret.plan,p.innov,c.d,1,**p.grid)
        r=self.rlib
        r.fixed_head8(p.ret.plan,self.meta,c.layer,c.d,threads=c.n)
        r.fixed_pack8(p.innov,self.nib,self.step,threads=c.n*c.d//2)
        r.rans_encode8(self.nib,self.freq,self.start,self.scratch,self.lengths,self.stride,c.d,0,threads=c.n)
        torch.cumsum(self.stride,0,dtype=torch.int32,out=self.ends)
        r.rans_pack8(self.scratch,self.lengths,self.ends,self.meta,self.wire,c.d,0,threads=(128,c.n),group_size=(128,1))
        r.rans_decode8(self.wire,self.ends,self.freq,self.start,self.lut,self.unpacked,self.valid,c.d,0,threads=c.n)
        r.fixed_unpack8(self.unpacked,p.ret.out,self.step,threads=c.n*c.d//2)
        lib.combine8(c.gpu_incoming,c.gpu_local,p.ret.out,hp,p.out,c.d,1,threads=(c.d,c.t),group_size=(128,1))
    def check(self,cal):
        self.run();p=self.base;c=self.c
        nibs=self.nib.cpu().numpy();source=p.innov.cpu()
        syms,q,_=entropy.fixed_quant(source,self.step)
        sizes,_=entropy.stream_sizes(syms,np.array(cal["fit_counts"]),entropy.compile_reference())
        packed=syms[:,::2]|(syms[:,1::2]<<4)
        assert np.array_equal(nibs,packed) and np.array_equal(nibs,self.unpacked.cpu().numpy())
        assert np.array_equal(sizes,self.lengths.cpu().numpy())
        assert self.valid.cpu().min().item()==1 and torch.equal(q,p.ret.out.cpu())
        assert torch.equal(p.sender.out,p.owner.out)
        blob=self.wire[:int(self.ends[-1].item())].cpu().numpy()
        cpu=scalar.encode(source,c.rows,c.peer,c.model,c.layer)
        assert np.array_equal(blob,cpu.records)
        return dict(encoded_bytes=len(blob),dispatch=p.dispatch.nbytes,exact_wire_on_gpu_operands=True,
                    wire_sha256=hashlib.sha256(self.wire[:int(self.ends[-1].item())].cpu().numpy()).hexdigest(),
                    symbols=c.n*c.d,exact_symbols=True,exact_fixed_reconstruction=True,independent_predictors_equal=True)

def measure(lib,rlib,folder,model,layer):
    path=folder/model/f"layer{layer:02d}.json"
    spec=ROOT/"phase8/schedules/results"/model/f"layer{layer:02d}.json"
    ident=dict(sources=source_lock()|{str(p.relative_to(ROOT)):sha(p) for p in
               [HERE/"entropy_gate.py",HERE/"fixed.metal",HERE/"rans.py",HERE/"rans.metal",fixed_path,ROOT/"phase8/schedules/fixed_wire.cpp",spec]})
    if path.exists():
        o=read(path);assert o["identity"]==ident;return o
    cal=read(spec)["entropy"]["predict_fixed"];c=Capture(model,layer,1024)
    e=Fixed(c,lib,rlib,cal);p=Program(c,baselines(model)["fp8_pred4"][layer],lib)
    check=e.check(cal);s={"E2":[],"fixed_width":[]};order=[];rng=random.Random(SEED+layer+(model=="granite"))
    for i in range(34):
        seq=list(s);rng.shuffle(seq)
        for arm in seq:
            j=timed(e.run if arm=="E2" else p.run)
            if i>=3:s[arm].append(list(j))
        if i>=3:order.append(seq)
    result=dict(identity=ident,check=check,n=1024,model=model,layer=layer,bindings=c.bindings,
                samples_us=s,order=order,cols=["device_us","wall_us"])
    write(path,result);print(model,layer,round(float(np.median(np.asarray(s["E2"])[:,0]-np.asarray(s["fixed_width"])[:,0]))),flush=True)
    return result

def summarize(folder,model):
    rows=[read(p) for p in sorted((folder/model).glob("layer*.json"))]
    w=traffic(model);assert len(w)==len(rows);norm=w/w.sum()
    time=np.asarray([[r["samples_us"][k] for k in ("E2","fixed_width")] for r in rows])
    t=np.einsum("l,lkrm->krm",norm,time);delta=t[0,:,0]-t[1,:,0]
    boot=np.random.default_rng(SEED).integers(31,size=(20000,31));bt=np.median(delta[boot],1)
    summary=dict(model=model,primary="FP8 dispatch + fitted uniform predictive return",n=1024,weights=norm.tolist(),
                 p50_us=dict(E2=np.median(t[0],0).tolist(),fixed_width=np.median(t[1],0).tolist()),
                 median_difference_us=float(np.median(delta)),upper95_us=float(np.quantile(bt,.95)),
                 lower95_us=float(np.quantile(bt,.05)),passed=bool(np.quantile(bt,.95)<=0))
    write(folder/(model+".json"),summary);print(summary["model"],summary["median_difference_us"],summary["upper95_us"])

def main():
    a=argparse.ArgumentParser();a.add_argument("--models",nargs="+",default=["olmoe","granite"]);a.add_argument("--summarize-only",action="store_true")
    a.add_argument("--output",type=Path,default=HERE/"results/entropy_gate");args=a.parse_args()
    torch.set_num_threads(1)
    for model in args.models:
        if not args.summarize_only:
            lib=shader();rlib=torch.mps.compile_shader((HERE/"rans.metal").read_text()+(HERE/"fixed.metal").read_text())
            for l in range(16 if model=="olmoe" else 24):measure(lib,rlib,args.output,model,l)
        if len(list((ROOT/"phase8/codec/results/baselines"/model).glob("batch*.json")))==3:summarize(args.output,model)
    if all((args.output/(m+".json")).is_file() for m in ("olmoe","granite")):
        report={}
        for model in ("olmoe","granite"):
            rec=read(args.output/(model+".json"))
            rec["sha256"]={str(p.relative_to(ROOT)):sha(p) for p in sorted((args.output/model).glob("layer*.json"))}
            report[model]=rec
        dest=(HERE/"entropy_gate.json") if args.output.resolve()==(HERE/"results/entropy_gate").resolve() else (args.output/"summary.json")
        if dest.exists():
            assert read(dest)==report,"Use a fresh result directory for a new measurement"
        else:write(dest,report)
if __name__=="__main__":main()
