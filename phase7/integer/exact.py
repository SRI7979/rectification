"""Bit-by-bit conformance on independent endpoint fields, CPU contraction orders and M4 kernels."""
import argparse
import copy
import hashlib
import json
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch

from fixed import ROOT, get_predictor, raw, parts, rounded_shift, to_f32_bits, weight_path
from fixtures import make
from apple import IntegerEndpoint,put

HERE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_counts(reference,subject):
    if reference.shape!=subject.shape:raise ValueError('Output shapes differ')
    bad=torch.where(reference.cpu()!=subject.cpu())
    result=dict(elements=reference.numel(),different=len(bad[0]))
    if len(bad[0]):
        i,j=int(bad[0][0]),int(bad[1][0])
        result.update(first=[i,j],wanted=int(reference[i,j]),found=int(subject[i,j]))
    return result


def gpu(w,side,rev):
    h,ix,e,g=side
    return IntegerEndpoint(w,put(h),put(ix),put(e.byte()),put(g),rev).run().cpu()


def check(w,source,home,seed):
    h,ix,e,g=source
    out=w.sender(h[ix],e,g).view(torch.int32)
    oh,ox,oe,og=home
    ref=w.home(oh[ox],oe,og).view(torch.int32)
    idx=torch.randperm(len(ix),generator=torch.Generator().manual_seed(seed))
    order=torch.randperm(e.shape[1],generator=torch.Generator().manual_seed(seed+1))
    result={'independent_home':exact_counts(out,ref),
            'reverse_CPU_dot_slot_order':exact_counts(out,w.evaluate(h[ix],e,g,True).view(torch.int32)),
            'normal_Metal_sender':exact_counts(out,gpu(w,source,0)),
            'reverse_Metal_home':exact_counts(out,gpu(w,home,1))}
    # Permute the input features and each latent basis together with its paired
    # operand. This independently permutes all three dot-product contractions.
    rng=np.random.default_rng(seed)
    pi,pz,pm=(rng.permutation(n) for n in (w.d,32,32))
    altered=copy.copy(w)
    altered.q=dict(V=np.ascontiguousarray(w.q['V'][pi][:,pz]),
                   C=np.ascontiguousarray(w.q['C'][:,pz][:,:,pm]),
                   U=np.ascontiguousarray(w.q['U'][pm]),b=w.q['b'])
    altered.i={k:v.astype(np.int32) for k,v in altered.q.items()}
    shuffled=(h[:,pi].contiguous(),ix,e[:,order],g[:,order])
    result['shuffled_Metal_contraction_order']=exact_counts(out,gpu(altered,shuffled,0))
    result['shuffled_CPU_contraction_order']=exact_counts(out,altered.sender(shuffled[0][ix],shuffled[2],shuffled[3]).view(torch.int32))
    answer=torch.empty_like(out)
    for s in torch.tensor_split(idx,3):
        if not len(s):continue
        unique,row=torch.unique(ox[s],sorted=True,return_inverse=True)
        z=gpu(w,(oh[unique],row.int(),oe[s][:,order],og[s][:,order]),1)
        answer[s]=z
    result['shuffled_rebatched_Metal_home']=exact_counts(out,answer)
    return result,out


def conversion():
    # Separate binary64 oracle, exact for a single BF16 significand and dyadic scale.
    b=np.arange(65536,dtype='u2');b=b[((b>>7)&255)!=255]
    val=(b.astype('u4')<<16).view('f4').astype('f8')
    s,e=parts(b);num=0
    for unit in range(-139,130):
        true=np.rint(np.ldexp(val,-unit))
        ok=np.abs(true)<=(1<<30)
        assert np.array_equal(rounded_shift(s[ok],unit-e[ok]),true[ok].astype(np.int32))
        num+=int(ok.sum())
    values=np.array([-1036320,-516128,-129,-128,-127,-3,-2,-1,0,1,2,3,127,128,129,516128,1036320],np.int32)
    with np.errstate(over='ignore'):
        for ex in range(-299,290):
            truth=np.ldexp(values.astype('f8'),ex).astype('f4').view('u4')
            observed=to_f32_bits(values,ex)
            assert np.array_equal(truth,observed)
    return dict(finite_bf16_input_patterns=len(b),signed_shift_elements=num,ieee_output_cases=589*len(values))


def edges(w):
    # Positive/negative zero, extrema, subnormals, exact half ties, sparse and all-zero active gates.
    h=torch.zeros(9,w.d,dtype=torch.int16)
    signs=torch.tensor([1,-32767,0,-32768,0x007f,-32641,0x7f7f,-129],dtype=torch.int16)
    h[0,:8]=signs
    h[1,:8]=torch.tensor([1,-32767,2,-32766,3,-32765,0,127],dtype=torch.int16)
    h[2,:256]=torch.arange(0x3f00,0x4000,dtype=torch.int16)
    h[3].fill_(0x3f80);h[4].fill_(-16512)
    h[5].fill_(0x4000);h[6].fill_(1)
    e=torch.arange(8).repeat(9,1).int()
    g=torch.tensor([[0.,1.,.5,.25,1/1024,3/1024,5/1024,0.]]*9).bfloat16()
    g[4].fill_(1);g[7].zero_();g[8].fill_(1)
    # Inputs may exceed deployed FP8 range here, but still exercise the integer contract.
    h=h.view(torch.bfloat16);ix=torch.arange(9,dtype=torch.int32)
    return (h,ix,e,g),(h.clone(),ix.clone(),e.clone(),g.clone())


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path)
    p.add_argument('--registration',required=True,type=Path);a=p.parse_args()
    if not a.registration.is_file() or a.output.exists():raise ValueError('Supply a frozen registration and a new report path')
    torch.set_num_threads(1)
    records=[];seed=72815
    for arch,layers in [('olmoe',16),('granite',24)]:
        for l in range(layers):
            w=get_predictor(arch,l)
            s,h,path=make(arch,l,17)
            result,out=check(w,s,h,seed+l)
            z=dict(model=arch,layer=l,trace=digest(path),weight_file=digest(weight_path(arch,l)),
                   real_rows=out.shape[0],width=out.shape[1],nonfinite_real_outputs=int((~torch.isfinite(out.view(torch.float32))).sum()),
                   installed_quantized_parameters={k:hashlib.sha256(w.q[k].tobytes()+w.exp[k].tobytes()).hexdigest() for k in w.q},
                   tests=result)
            if l==0:
                extra,last=check(w,*edges(w),seed+200)
                z['edges']=extra
                corrupt=last.clone();corrupt[0,0]^=1
                z['injected_bit_error']=exact_counts(last,corrupt)
                assert z['injected_bit_error']['different']==1
            records.append(z)
    totals=[v for r in records for name in ['tests','edges'] for v in r.get(name,{}).values()]
    obj=dict(system=platform.platform(),torch_version=str(torch.__version__),
             hardware=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),rows=records,conversion=conversion(),groups=len(records),elements=sum(v['elements'] for v in totals),
             differing=sum(v['different'] for v in totals),registration=digest(a.registration),protocol=digest(HERE/'PROTOCOL.md'),
             sources={str(x.relative_to(ROOT)):digest(x) for x in [Path(__file__).resolve(),HERE/'fixed.py',HERE/'predict.metal',HERE/'apple.py',HERE/'fixtures.py']})
    obj['passed']=obj['differing']==0
    a.output.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    print(obj['elements'],obj['differing'],obj['conversion'])


if __name__=='__main__':main()
