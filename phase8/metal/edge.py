"""Check scalar tie, sign, zero-scale and zero-row cases separately from empirical round trips."""
from bench import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--output",type=Path,default=HERE/"results/boundaries.json");a=ap.parse_args()
    if a.output.exists():raise ValueError("Provide an unused output path")
    torch.set_num_threads(1);lib=shader()
    c=Capture("granite",5,96);result={}
    pattern=torch.tensor([0.,-0.,.25,-.25,.75,-.75,1.25,-1.25,1.75,-1.75,2.5,-2.5,3.5,-3.5,5.,-5.])
    for kind in ["fp8","nv4","mx4","int4","fit4","rot3"]:
        values=torch.zeros(c.n,c.d);values[1:]=pattern.repeat(c.d//16)
        values[2::3,::32]=6.;values[3::3,::128]=448.
        values[2::4,16:32]=0;values[2::4,32:48]=.0001
        values[1]=torch.tensor([.5,1.5,2.5,3.5,4.5,5.5,6.5,7.]).repeat(c.d//8)
        wire=Packet(c,kind,True,lib);wire.pack(put(values));got=wire.decode().cpu()
        ref,q=cpu_return(c,kind,values);check=audit_packet(wire,list(ref))
        check["different_decoded_coordinates"]=int((got!=q).sum())
        assert not check["different_bytes"] and not check["different_decoded_coordinates"],(kind,check)
        result[kind]=check
    write(a.output,dict(rows=c.n,width=c.d,stress="Signed zero, midpoint ties, zero FP8/NV rows, tiny and zero subblocks, INT4 odd/even round-to-nearest",
                        sources={str(p.relative_to(ROOT)):sha(p) for p in [HERE/"edge.py",HERE/"wire.metal",ROOT/"phase8/codec/packets.py"]},formats=result))
if __name__=="__main__":main()
