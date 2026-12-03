from core9 import *
import torch
sys.path.insert(0,str(ROOT/'phase6/resident'))
from timer import timed
def put(a):return torch.from_numpy(np.ascontiguousarray(a)).to('mps')
def alloc(shape,t):return torch.empty(shape,device='mps',dtype=t)
def run(m,w):
    lib=torch.mps.compile_shader((H/'wire.metal').read_text())
    group=read(H/'tables'/(m+'.json'))['best'];cpu=Codec(m,group)
    for b,leg in enumerate(('dispatch','combine')):
        for n in (96,1024):
            dest=H/'metal'/f'{m}-{leg}-{n}.json'
            if dest.exists():continue
            # Fixed-pitch routed bucket at layer 5; concatenate real development rows.
            samples=[]
            for path in sorted((H.parent/'fp8_entropy/captures'/m).glob('*.npz')):
                with np.load(path) as data:
                    for l,di,wire,x in groups(data,w):
                        if l==5 and di==b and (b or wire[0,10]==1):samples.append(wire)
            matrix=np.concatenate(samples);matrix=matrix[np.arange(n)%len(matrix)]
            raw=put(matrix);pitch=matrix.shape[1];side=pitch-w-w//64
            f,c,lut=[put(a[5,b]) for a in (cpu.f,cpu.c,cpu.lut)]
            scratch=alloc(n*(2*w+32),torch.uint8);packet=alloc(n*(2*pitch+256),torch.uint8);out=torch.empty_like(raw)
            lengths,ends,pitches,starts=[alloc(n,torch.int32) for _ in range(4)]
            def enc():
                lib.encode9(raw,f,c,scratch,lengths,pitches,w,side,group,threads=n)
                torch.cumsum(pitches,0,dtype=torch.int32,out=ends)
                lib.pack9(raw,scratch,lengths,ends,packet,w,side,threads=(128,n),group_size=(128,1))
            def dec():
                lib.offsets9(packet,starts,n,w,side,threads=1)
                lib.decode9(packet,starts,f,c,lut,out,w,side,group,threads=n)
            enc();dec()
            assert np.array_equal(out.cpu().numpy(),matrix)
            reference=np.empty(n*(2*pitch+256),dtype=np.uint8)
            want,_=cpu.call(5,b,matrix,w,encoded=reference)
            used=int(want.sum())
            assert np.array_equal(packet[:used].cpu().numpy(),reference[:used])
            assert np.array_equal(pitches.cpu().numpy(),want)
            times=[]
            for rep in range(14):
                a,e=(enc,dec) if rep%2==0 else (dec,enc)
                first=timed(a)[0];second=timed(e)[0]
                if rep>=3:times.append([first,second] if rep%2==0 else [second,first])
            t=np.median(times,axis=0);saving=matrix.size-int(want.sum())
            save(dest,dict(raw=matrix.size,coded=int(want.sum()),times_us=times,
                encode_GBs=matrix.size/t[0]/1000,decode_GBs=matrix.size/t[1]/1000,
                break_even_GBs=saving/t.sum()/1000))
if __name__=='__main__':
    run('olmoe',2048);run('granite',1024)
