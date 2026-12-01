"""Independent physical packet, history and combine parity gate, ahead of any CUDA timing."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import os

import numpy as np
import torch
from safetensors.torch import load_file
from cuda_codec import CudaCodec,HERE,SOURCE
from cuda_host import HostCodec
from study import registry
from common import Store
from codec import unpacked,levels,signs,basis
from wire4 import encode4,decode4,parts4

FIXTURE = HERE/"cuda_results"/"captured.safetensors"

def discrepancy(a,b):
    a=a.to(torch.float64);b=b.to(torch.float64)
    return (a-b).abs().max().item() if a.numel() else 0.

def tight_transform(got,ref,arm):
    # Each output of a normalized length-B Hadamard transform is a signed sum.
    # Both dense matmul and FWHT have componentwise absolute error bounded by
    # gamma_B times the largest row L2 norm. Use 2x for comparing two evaluations.
    if not arm.rot:
        assert torch.equal(got,ref),(got-ref).abs().max()
        return
    b=abs(arm.rot);unit=2.**-24
    scale=ref.reshape(-1,b).double().norm(dim=1)
    bound=2*(b+1)*unit/(1-(b+1)*unit)*scale
    error=(got.double()-ref.double()).reshape(-1,b).abs().amax(1)
    assert bool((error<=bound).all()),(float(error.max()),float(bound.max()))

def orthogonal_oracle(wire,a,width):
    """Independent dense FP64 inverse rotation from the *physical* code bytes."""
    part,_,_=parts4(a,width)
    ids=torch.from_numpy(unpacked(wire[:,16:16+part],a.bits)).long()
    sc=torch.from_numpy(wire[:,16+part:].copy()).view(torch.float16).float()
    z=levels(a)[ids] if a.codec=="lloyd" else ids.float()-3
    z=(z.reshape(len(wire),-1,a.group)*sc.unsqueeze(-1)).reshape(-1,abs(a.rot)).double()
    b=abs(a.rot)
    # Rebuild the sign matrix and normalization directly in FP64.
    h=basis(b).sign().double()/(b**.5)
    oracle=(z@h).reshape(len(wire),width)
    return oracle*signs(width).double() if a.rot>0 else oracle

def encoded_np(w):
    return w.detach().cpu().numpy()

def same(a,b):
    assert torch.equal(a,b),discrepancy(a,b)

def frozen_packet(u,a,t,s,layer,flag):
    w=encode4(u,a,t.long(),s.long(),layer)
    if flag is not None:w[:,14]|=flag.numpy()
    return w

def write_observation(output,av,bv,part):
    counts = (
        ("header",av[:,:16],bv[:,:16]),
        ("code",av[:,16:16+part],bv[:,16:16+part]),
        ("parameter",av[:,16+part:],bv[:,16+part:]))
    for label,left,right in counts:
        output[label+"_bytes"]+=left.size
        output[label+"_different"]+=int(np.count_nonzero(left!=right))
    assert np.array_equal(av[:,:16],bv[:,:16])
    output["packets"]+=len(av)

def one_arm(ctor,name,a,width,fixture,device):
    c=ctor(name,width,a.ranks,device)
    token=fixture["tokens"];sender=fixture["senders"];m=len(token)
    n=int(token.max())+2
    # Positional mapping excludes all local-sender pairs.
    slots=token*(a.ranks-1)+sender-(sender>token%a.ranks).int()
    state=c.state(n*(a.ranks-1))
    golden=[Store("q8",n,a.ranks,width) for _ in range(c.spec.banks)]
    keys=(token*a.ranks+sender).long()
    assert state.nbytes==sum(s.nbytes for s in golden)
    report=Counter()
    wire_digest=hashlib.sha256();reference_digest=hashlib.sha256()
    history_digest=hashlib.sha256();reference_history_digest=hashlib.sha256()
    first=None
    for j,layer in enumerate(fixture["layers"].tolist()):
        y=fixture[f"y_{layer}"][:,:width].contiguous()
        p=fixture[f"p_{layer}"][:,:width].contiguous() if a.prediction else None
        flag=torch.tensor([0,4,8],dtype=torch.uint8) if a.prediction and j==1 else None
        applied=p if flag is None else torch.where((flag==4)[:,None],0.,torch.where((flag==8)[:,None],p*.5,p))
        order=torch.tensor([2,0,1] if j%2 else [1,2,0])
        args=[v[order].to(device) for v in (y,token,sender,slots)]
        sp=p[order].to(device) if p is not None else None
        flags=flag[order].to(device) if flag is not None else None
        c.validate_plan(args[1],args[2],args[3],state,flags)
        w,z=c.encode(*args[:3],layer,prediction=sp,state=state,slots=args[3],flags=flags,return_local=True)
        # Receiver owns only the physical packet, its own per-row prediction, and its route plan.
        inv=torch.argsort(order)
        wire=w[inv.to(device)].contiguous()
        rp=p.to(device).clone() if p is not None else None
        recv=c.decode(wire,prediction=rp).cpu()
        loc=z[inv.to(device)].cpu();expected_local=loc if applied is None else loc+applied
        same(recv,expected_local)
        if j==0:first=wire.clone()
        part,params,head=parts4(a,width)
        assert w.shape==(m,part+params+head) and w.stride()==(part+params+head,1)
        old=[s.get(keys) for s in golden]
        e=y.float() if p is None else y.float()-applied
        u=e if not old else e+a.gain*(old[0] if len(old)==1 else .35*old[0]+.65*old[1])
        ref_wire=frozen_packet(u,a,token,sender,layer,flag)
        arr=encoded_np(wire)
        wire_digest.update(arr.tobytes());reference_digest.update(ref_wire.tobytes())
        write_observation(report,arr,ref_wire,part)
        ref_z=decode4(ref_wire,a,width,layer)
        receiver_ref=decode4(arr,a,width,layer)
        tight_transform(loc,receiver_ref,a)
        if a.rot:
            oracle=orthogonal_oracle(arr,a,width)
            report["fast_vs_fp64_sse"]+=(loc.double()-oracle).square().sum().item()
            report["frozen_vs_fp64_sse"]+=(receiver_ref.double()-oracle).square().sum().item()
            report["fp64_energy"]+=oracle.square().sum().item()
        report["same_wire_reference_decoder_max"]=max(report["same_wire_reference_decoder_max"],discrepancy(loc,receiver_ref))
        report["independent_reference_reconstruction_max"]=max(report["independent_reference_reconstruction_max"],discrepancy(loc,ref_z))
        report["independent_reference_reconstruction_sse"]+=(loc-ref_z).double().square().sum().item()
        report["reference_energy"]+=ref_z.double().square().sum().item()
        for k,s in enumerate(golden):
            beta=(.7,.3)[k] if a.method=="echo" else a.beta
            r=u-ref_z
            s.put(keys,beta*old[k]+(1-beta)*r if beta else r)
            aq,asc=state.arrays[k*2:k*2+2]
            # Compare only written rows, including integer codes and binary16 scale bits.
            q=aq.cpu()[slots.long()];scale=asc.cpu()[slots.long()]
            pos=s.positions(keys);rq=s.data[pos];rs=s.scales[pos]
            for dgt,values in ((history_digest,(q,scale)),(reference_history_digest,(rq,rs))):
                for v in values:dgt.update(v.contiguous().view(torch.uint8).numpy().tobytes())
            report["state_codes"]+=q.numel();report["state_code_different"]+=int((q!=rq).sum())
            report["state_scales"]+=scale.numel();report["state_scale_different"]+=int((scale!=rs).sum())
        # Same receiver outputs must combine identically, even with physical arrival order permuted.
        shuffled=w.flip([0]).contiguous()
        arrival=order.flip([0])
        packet_index=torch.full((n,a.ranks),-1,dtype=torch.int32)
        for k,source in enumerate(arrival):packet_index[token[source],sender[source]]=k
        rp=p[arrival].to(device).contiguous() if p is not None else None
        gen=torch.Generator().manual_seed(51050+layer)
        local=torch.randn(n,width,generator=gen).mul(.08).bfloat16()
        mixed=c.combine(shuffled,packet_index.to(device),local.to(device),prediction=rp).cpu()
        combined=torch.zeros(n,width)
        homes=torch.arange(n)%a.ranks
        for send in range(a.ranks):
            combined[homes==send]+=local[homes==send]
            mask=sender==send
            combined[token[mask].long()]+=recv[mask]
        same(mixed,combined.bfloat16());report["combined_coordinates"]+=mixed.numel()
    untouched=torch.ones(state.capacity,dtype=torch.bool)
    untouched[slots.long()]=False
    assert all(not bool(x[untouched.to(device)].any()) for x in state.arrays)
    # Exact independent-forward reset, including all second-bank scales.
    state.reset()
    assert all(not bool(x.any()) for x in state.arrays)
    layer=fixture["layers"][0].item();y=fixture[f"y_{layer}"][:,:width].contiguous()
    p=fixture[f"p_{layer}"][:,:width].contiguous().to(device) if a.prediction else None
    wire=c.encode(y.to(device),token.to(device),sender.to(device),layer,prediction=p,state=state,slots=slots.to(device))
    same(wire,first)
    r=dict(report);r["state_bytes"]=state.nbytes;r["wire_bytes_per_message"]=c.packet_bytes
    r.update(wire_sha256=wire_digest.hexdigest(),cpu_reference_wire_sha256=reference_digest.hexdigest(),
             q8_sha256=history_digest.hexdigest(),cpu_reference_q8_sha256=reference_history_digest.hexdigest())
    r["reference_relative_l2"]=(report["independent_reference_reconstruction_sse"]/max(1e-30,report["reference_energy"]))**.5
    if a.rot:
        r["fast_vs_fp64_relative_l2"]=(r["fast_vs_fp64_sse"]/r["fp64_energy"])**.5
        r["frozen_vs_fp64_relative_l2"]=(r["frozen_vs_fp64_sse"]/r["fp64_energy"])**.5
    return r

def controls(ctor,device,arms):
    # Explicit finite, exactly representable inputs. Constant/zero groups and
    # symmetric ties for round-to-even, code thresholds, subnormal half scales.
    out={}
    t=torch.tensor([0,0,1],dtype=torch.int32);s=torch.tensor([1,2,0],dtype=torch.int32)
    sl=torch.tensor([0,1,2],dtype=torch.int32)
    v=torch.zeros(3,256)
    v[0,::32]=-3.;v[0,1::32]=3.;v[0,2::32]=1.
    v[1]=.125;v[2]=torch.arange(256).remainder(8).sub(4)*2.**-23
    for name in ("grouped_bf16","fitted2","rotated2","wide3_plain"):
        c=ctor(name,256,8,device)
        w,z=c.encode(v.to(device),t.to(device),s.to(device),3,return_local=True)
        ref=frozen_packet(v,arms[name],t,s,3,None)
        arr=encoded_np(w);same(z,c.decode(w))
        # At signed zero, dense and butterfly rotations may choose different
        # codes: require strict equality on metadata and own-wire decoding;
        # count every changed code, including ties, and report output deviation.
        tight_transform(z.cpu(),decode4(arr,arms[name],256,3),arms[name])
        part,_,_=parts4(arms[name],256)
        assert np.array_equal(arr[:,:16],ref[:,:16]) and np.array_equal(arr[:,16+part:],ref[:,16+part:])
        delta=discrepancy(z.cpu(),decode4(ref,arms[name],256,3))
        byte_diffs=(arr[:,16:16+part]!=ref[:,16:16+part]).sum(1)
        out[name]=dict(code_bytes_different=int(byte_diffs.sum()),code_bytes_different_by_row=byte_diffs.tolist(),
                       same_wire_decoder_max=discrepancy(z.cpu(),decode4(arr,arms[name],256,3)),
                       independent_reference_decoder_max=delta)
        if name=="rotated2":
            # A different code is harmless at zero scale. Every other changed
            # index must be an adjacent-code decision at a true midpoint to
            # within the forward transform's FP32 roundoff bound.
            ix=torch.from_numpy(unpacked(arr[:,16:16+part],2)).long()
            jx=torch.from_numpy(unpacked(ref[:,16:16+part],2)).long()
            scale=torch.from_numpy(ref[:,16+part:].copy()).view(torch.float16).double().repeat_interleave(16,1)
            changed=ix!=jx;positive=changed&(scale!=0)
            out[name]["changed_indices_at_zero_scale"]=int((changed&(scale==0)).sum())
            out[name]["changed_indices_at_nonzero_scale"]=int(positive.sum())
            if positive.any():
                assert bool(((ix-jx).abs()[positive]==1).all())
                b=32
                src=v.reshape(-1,b).double();norm=src.norm(dim=1,keepdim=True)
                oracle=(src@(basis(b).sign().double()/(b**.5))).reshape_as(v)
                book=levels(arms[name]).double()
                midpoint=(book[ix]+book[jx])*.5*scale
                tol=(2*(b+1)*2.**-24*norm).expand_as(src).reshape_as(v)
                assert bool(((oracle-midpoint).abs()[positive]<=tol[positive]).all())
        elif not arms[name].rot:same(torch.from_numpy(arr),torch.from_numpy(ref))
    for history,plain in (("phase3_cr","fitted2"),("shared32_single","shared32_plain"),("rotated_dual","rotated2")):
        c=ctor(history,256,8,device,gain=0);stateless=ctor(plain,256,8,device)
        state=c.state(3)
        for a in state.arrays:a.fill_(1)
        x=v.to(device);tokens=t.to(device);senders=s.to(device);slots=sl.to(device)
        p=(v*.71-.012).to(device) if c.spec.predictive else None
        w=c.encode(x,tokens,senders,4,prediction=p,state=state,slots=slots)
        same(w,stateless.encode(x,tokens,senders,4,prediction=p))
        out[history+"_gain_zero"]="exact packet equality from nonzero history"
    # Rank-local rows need home IDs distinct from flattened row offsets. Test
    # empty receives and a nonempty subset whose homes are both rank seven.
    c=ctor("fitted2",256,8,device)
    empty_tokens=t[:0].to(device);ey=v[:0].to(device)
    empty=c.encode(ey,empty_tokens,empty_tokens,2)
    assert empty.shape==(0,c.packet_bytes) and c.decode(empty).shape==(0,256)
    homes=torch.tensor([7,7],dtype=torch.int32,device=device)
    local=v[:2].bfloat16().to(device)
    ix=torch.full((2,8),-1,dtype=torch.int32,device=device)
    same(c.combine(empty,ix,local,home_ids=homes),local)
    r=torch.tensor([7,15],dtype=torch.int32,device=device)
    src=torch.tensor([0,1],dtype=torch.int32,device=device)
    w=c.encode(v[1:].to(device),r,src,2)
    ix[torch.arange(2,device=device),src.long()]=torch.arange(2,dtype=torch.int32,device=device)
    same(c.combine(w,ix,local,home_ids=homes),(c.decode(w)+local.float()).bfloat16())
    out["rank_local_homes_and_empty_receives"]="exact BF16 combine"
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--device",choices=["host","cuda"],required=True)
    parser.add_argument("--output",type=Path)
    opt=parser.parse_args()
    torch.set_num_threads(1)
    # Preload historical code and the tiny portable development fixture.
    meta=json.loads((FIXTURE.parent/"fixture.json").read_text())
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest()==meta["fixture_sha256"]
    arms=registry();fixture=load_file(str(FIXTURE))
    if opt.device=="cuda":
        if not torch.cuda.is_available():raise SystemExit("CUDA parity requires a physical NVIDIA device.")
        if torch.cuda.get_device_capability()[0]<8:raise SystemExit("Native BF16 requires SM80 or newer.")
        device="cuda";ctor=CudaCodec;hw=torch.cuda.get_device_name()
    else:device="cpu";ctor=HostCodec;hw=platform.platform()+" "+platform.machine()
    output=opt.output or HERE/"cuda_results"/(opt.device+"_parity.json")
    report=dict(device=opt.device,hardware=hw,torch=torch.__version__,
                scope="identical kernel bodies and explicit warp lane model on CPU" if opt.device=="host" else "CUDA NVRTC kernels executed on a physical NVIDIA GPU",
                kernel_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),fixture_sha256=meta["fixture_sha256"],
                checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                controls=controls(ctor,device,arms),results={},passed=False)
    if opt.device=="host":
        report["simulator_source_sha256"]={p:hashlib.sha256((HERE/"cuda"/p).read_bytes()).hexdigest() for p in ("host_ops.hpp","host.cpp")}
        report["warp_schedule_seed"]=int(os.environ.get("RECT_FIBER_SEED","51064"))
    if opt.device=="cuda":
        import cupy
        report["gpu_info"]=dict(torch_cuda=torch.version.cuda,cupy=cupy.__version__,
            driver=cupy.cuda.runtime.driverGetVersion(),runtime=cupy.cuda.runtime.runtimeGetVersion(),
            capability=torch.cuda.get_device_capability(),uuid=str(getattr(torch.cuda.get_device_properties(torch.cuda.current_device()),'uuid','unavailable')))
    for width in (1024,2048):
        for name,a in arms.items():
            rec=one_arm(ctor,name,a,width,fixture,device)
            report["results"][f"{name}/{width}"]=rec
            print(f"{name}/{width}: {rec['code_different']} code bytes, {rec['parameter_different']} parameter bytes differ; relative L2 {rec['reference_relative_l2']:.3g}",flush=True)
    # Initial 1e-6 inter-implementation L2 probe remains in host_probe.json.
    # Its wide-transform failure motivates an independent analytic check; actual
    # packets and q8 state stay bitwise gates. Bound the factorized transform
    # against a dense FP64 oracle and both FP32 implementations against the
    # forward-error bound in tight_transform. Neither compares LM outputs.
    report["passed"]=all(
        r["code_different"]==0 and r["parameter_different"]==0 and
        r.get("fast_vs_fp64_relative_l2",0)<=1e-6 and
        r.get("state_code_different",0)==0 and r.get("state_scale_different",0)==0
        for r in report["results"].values())
    if opt.device=="cuda":
        canonical=json.loads((HERE/"cuda_results"/"host_parity.json").read_text())
        assert canonical["fixture_sha256"]==report["fixture_sha256"]
        report["matches_frozen_m4_digests"]=all(
            r["wire_sha256"]==canonical["results"][k]["cpu_reference_wire_sha256"] and
            r["q8_sha256"]==canonical["results"][k]["cpu_reference_q8_sha256"]
            for k,r in report["results"].items())
        report["passed"] &= report["matches_frozen_m4_digests"]
    report["gate"] = "Zero captured header, payload, metadata and q8 state mismatches. Both FP32 decoders satisfy per-block forward-error bounds; fast FWHT relative L2 versus FP64 <= 1e-6. Synthetic midpoint ties reported separately."
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(report,indent=2)+"\n")
    if not report["passed"]:raise SystemExit("Numerical divergence found. Consult parity report before benchmarking.")
    print("All parity gates passed.",flush=True)

if __name__=="__main__":main()
