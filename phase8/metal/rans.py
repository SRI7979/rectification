"""Native independent one-state byte-rANS round trips on four real development streams."""
import argparse
import random
from bench import *
sys.path.insert(0,str(ROOT/"phase8/schedules"))
import entropy

def table(freq):
    start=np.cumsum(np.r_[0,freq[:-1]]).astype(np.uint16)
    lut=np.repeat(np.arange(16,dtype=np.uint8),freq.astype(int))
    return tuple(put(torch.from_numpy(x.copy())) for x in (freq,start,lut))

def bench(lib,sample,counts,n,mode,model):
    nbase,width=sample.shape
    # Exact independently verified stream lengths, before cyclic row expansion.
    sizes,freq=entropy.stream_sizes(sample,counts,entropy.compile_reference())
    idx=np.arange(n)%nbase
    nibbles=np.ascontiguousarray(sample[idx,::2]|(sample[idx,1::2]<<4))
    source=put(torch.from_numpy(nibbles));f,start,lut=table(freq)
    params=(width//64)*4 if mode.endswith("fit") else 0
    # Headers/parameter WIDTHS match real formats; metadata contents are opaque to this lossless transform.
    rng=np.random.default_rng(SEED);meta=put(torch.from_numpy(rng.integers(0,256,(n,16+params),dtype=np.uint8)))
    scratch=alloc(n*(2*width+4),torch.uint8);lengths,stride,ends=(alloc(n,torch.int32) for _ in range(3))
    wire=alloc(n*(2*width+28+params),torch.uint8);out=alloc(source.shape,torch.uint8);valid=alloc(n,torch.int32)
    def encode():
        lib.rans_encode8(source,f,start,scratch,lengths,stride,width,params,threads=n)
        torch.cumsum(stride,0,dtype=torch.int32,out=ends)
        lib.rans_pack8(scratch,lengths,ends,meta,wire,width,params,threads=(128,n),group_size=(128,1))
    def decode():
        lib.rans_decode8(wire,ends,f,start,lut,out,valid,width,params,threads=n)
    encode();decode()
    assert torch.equal(valid.cpu(),torch.ones(n,dtype=torch.int32))
    assert np.array_equal(nibbles,out.cpu().numpy()) and np.array_equal(sizes[idx],lengths.cpu().numpy())
    blob=wire[:int(ends[-1].cpu())].cpu().numpy();pad=(-sizes[idx].astype(np.int64)-20-params)%4
    assert len(blob)==int(((sizes[idx]+20+params)+pad).sum())
    raw={"encode":[],"decode":[],"both":[]};order=[]
    seed=SEED+n+(model=="olmoe")+sum(mode.encode());rnd=random.Random(seed)
    for j in range(14):
        seq=list(raw);rnd.shuffle(seq)
        for name in seq:
            op=encode if name=="encode" else decode if name=="decode" else lambda:(encode(),decode())
            t=timed(op)
            if j>=3:raw[name].append(list(t))
        if j>=3:order.append(seq)
    return dict(model=model,messages=n,width=width,mode=mode,layer=5,independent_source_rows=nbase,seed=seed,
                row_selection="First n modulo 32 archived layer-5 sample rows",verified_stream_lengths=True,verified_symbols=n*width,
                record_bytes=len(blob),sha256_encoded=hashlib.sha256(blob).hexdigest(),sha256_packed_nibbles=hashlib.sha256(nibbles).hexdigest(),
                median_us={k:np.median(v,axis=0).tolist() for k,v in raw.items()},raw_us=raw,order=order)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,default=HERE/"results/rans.json")
    a=ap.parse_args();torch.set_num_threads(1);src=HERE/"rans.metal";lib=torch.mps.compile_shader(src.read_text())
    paths=[src,HERE/"rans.py",HERE/"PROTOCOL.md",ROOT/"phase8/schedules/entropy.py",ROOT/"phase8/schedules/rans.cpp"]
    lock={str(p.relative_to(ROOT)):sha(p) for p in paths};records=[]
    for model in ("granite","olmoe"):
        p=ROOT/"phase8/schedules/results"/f"entropy_{model}.npz";lock[str(p.relative_to(ROOT))]=sha(p)
        with np.load(p) as data:
            for n in (8,96,1024):
                for j,mode in enumerate(entropy.MODES):
                    records.append(bench(lib,data["sample_codes"][5,j],data["fit_counts"][5,j],n,mode,model))
    result=dict(torch=str(torch.__version__),system=platform.platform(),protocol_sha256=sha(HERE/"PROTOCOL.md"),
                sources=lock,order=["device_command_buffer_us","synchronized_wall_us"],rows=records)
    if a.output.exists():raise ValueError("Provide an unused result path")
    write(a.output,result)
if __name__=="__main__":main()
