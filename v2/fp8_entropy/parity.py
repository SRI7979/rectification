"""Independently frame, parse and restore whole real packets for every article."""
import bisect
import struct
import numpy as np
from analyze import HERE, groups, normalize, setup_lib, save

LOW=1<<23
def frame(wire,codes,freq,packet):
    width=len(codes); offset=16+3*int(wire[10])
    state=LOW; emitted=bytearray(); cumulative=freq.cumsum(axis=1)-freq
    for i in reversed(range(width)):
        t=i//128 if len(freq)>1 else 0
        s=codes[i]; f=int(freq[t,s])
        while state>=((LOW//4096)<<8)*f:
            emitted.append(state&255);state>>=8
        state=(state//f)*4096+state%f+int(cumulative[t,s])
    stream=struct.pack("<I",state)+emitted[::-1]
    metadata=b""
    if packet:
        mask=freq[0]>0
        metadata=np.packbits(mask,bitorder="little").tobytes()+freq[0,mask].astype("<u2").tobytes()
    body=wire[:offset].tobytes()+struct.pack("<I",len(stream))+metadata+stream+wire[offset+width:].tobytes()
    return body+bytes(-len(body)%128),len(stream)

def restore(body,freq,packet):
    width=int.from_bytes(body[12:14],"little"); offset=16+3*body[10]
    length=struct.unpack_from("<I",body,offset)[0]; p=offset+4
    if packet:
        mask=np.unpackbits(np.frombuffer(body[p:p+32],"u1"),bitorder="little").astype(bool);p+=32
        freq=np.zeros((1,256),np.uint16)
        freq[0,mask]=np.frombuffer(body[p:p+2*mask.sum()],"<u2");p+=2*mask.sum()
    ends=freq.cumsum(axis=1).tolist()
    state=struct.unpack_from("<I",body,p)[0];j=p+4; raw=bytearray()
    for i in range(width):
        t=i//128 if len(freq)>1 else 0
        slot=state%4096;s=bisect.bisect_right(ends[t],slot);raw.append(s)
        state=int(freq[t,s])*(state//4096)+slot-(ends[t][s-1] if s else 0)
        while state<LOW:state=(state<<8)+body[j];j+=1
    assert state==LOW and j==p+length
    end=j+2*(width//128);assert not any(body[end:])
    return body[:offset]+raw+body[j:end]

def run():
    fn=setup_lib()
    for name,width in [("olmoe",2048),("granite",1024)]:
        out=HERE/"results"/name
        hist=[np.load(out/f"{i:02}-hist.npy") for i in range(12)]
        total=sum(hist)
        for i,h in enumerate(hist):
            dest=out/f"{i:02}-parity.json"
            if dest.exists():continue
            train=total-h;checked=0
            with np.load(HERE/"captures"/name/f"{i:02}.npz") as d:
                chosen=set()
                for l,b,wire,x in groups(d,width):
                    if (l,b) in chosen:continue
                    chosen.add((l,b))
                    for mode in ("layer","group","packet"):
                        counts=train[l,b]
                        if mode=="layer":counts=counts.sum(0,keepdims=True)
                        if mode=="packet":counts=np.bincount(x[0],minlength=256)[None,:]
                        freq=np.stack([normalize(v,mode!="packet") for v in counts])
                        body,length=frame(wire[0],x[0],freq,mode=="packet")
                        assert restore(body,freq,mode=="packet")==wire[0].tobytes()
                        lengths=np.empty(1,np.int32)
                        assert fn(x[:1],1,width,len(freq),freq,lengths,1)==0 and lengths[0]==length
                        checked+=1
            save(dest,dict(exact_full_packet_comparisons=checked))
if __name__=="__main__":run()
