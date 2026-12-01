"""Localize recorded CPU rank parity failures without changing codec or gate tolerances."""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import sys
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import load_file

from adapter import register, shared, ROOT
import codec
import prediction_api
from common import Store
from wire4 import encode4, decode4, parts4

HERE = Path(__file__).resolve().parent

def load(path):
    return load_file(str(path))

def canonical(w, world):
    return w[(shared.u32(w, 0) * world + shared.u16(w, 4)).argsort()]

def encode(u, a, k, l):
    return torch.from_numpy(encode4(u, a, k // a.ranks, k % a.ranks, l))

def n_diff(a, b):
    return int((a != b).sum())

def magnitude(a, b):
    return float((a-b).abs().max()) if len(a) else 0.0

def same_count_blocks(h,ids,gates,senders,counts,params,ranks):
    out=h.new_empty((len(ids),h.shape[-1]),dtype=torch.float32)
    per_rank=len(params['b'])//ranks
    for count in counts.unique().tolist():
        ix=torch.where(counts==count)[0]
        e=ids[ix,:count];g=gates[ix,:count].float()
        assert (e//per_rank==senders[ix,None]).all()
        x=h[ix].float()@params['V'].float()
        latent=torch.zeros_like(x);bias=torch.zeros_like(out[ix])
        for j in range(count):
            bias+=params['b'][e[:,j]].float()*g[:,j,None]
        for expert in e.unique().tolist():
            rows,slot=torch.where(e==expert)
            latent[rows]+=(x[rows]@params['C'][expert].float())*g[rows,slot,None]
        out[ix]=bias+latent@params['U'].float()
    return out

def local_alternatives(h, ids, gates, sender, counts, params, ranks):
    """Each rank sees only its owned dispatch rows. No other rank's batching information."""
    n, d = h.shape
    bucketed = same_count_blocks(h,ids,gates,sender,counts,params,ranks)
    # Adjudicate in double using the BF16 inputs/weights and deterministic per-message work.
    # Explicitly cast only the final predictor to FP32. Sender and owner evaluate independently.
    canonical = torch.empty(n,d)
    for i in range(n):
        count = int(counts[i])
        e, g = ids[i,:count], gates[i,:count].double()
        x = h[i].double() @ params['V'].double()
        b = (params['b'][e].double()*g[:,None]).sum(0)
        z = torch.zeros(params['U'].shape[0],dtype=torch.float64)
        for j in e.argsort().tolist():
            z += (x @ params['C'][e[j]].double())*g[j]
        canonical[i] = (b + z @ params['U'].double()).float()
    return {'local_count_buckets':bucketed,'per_message_fp64':canonical}

def operands(fixture, m, capture, l, reverse=False):
    T, R, E, H = (m[x] for x in ('tokens','world','experts','width'))
    def archived(path):
        assert shared.file_sha(fixture/path) == m['files'][path]
        return load(fixture/path)
    files = [archived(f'rank{i}/{l:02d}.safetensors') for i in range(R)]
    path = shared.weight_path(m['architecture'], l)
    assert shared.file_sha(path) == m['predictor_sha256'][str(l)]
    p = load(path)
    h, e, g, raw = (capture[f'{l}/{k}'][:T] for k in ('h','experts','gates','raw'))
    e = e.long()
    active, inv = (torch.arange(T)[:,None]*R + e//(E//R)).flatten().unique(sorted=True,return_inverse=True)
    groups = torch.zeros(len(active),H).index_add_(0,inv,(raw*g[:,:,None]).flatten(0,1).float()).bfloat16().float()
    mask = active%R != (active//R)%R
    keys = active[mask]
    gold = groups[mask]
    with patch.object(prediction_api,'weights',lambda *args: dict(kind='shared',**p)):
        ref_pred, ref_home = prediction_api.endpoints('shared32',l,h,g,e,keys,R,E)
    sends = []
    alternatives={}
    rank_home = torch.empty_like(ref_pred)
    for home,f in enumerate(files):
        t = f['tokens']
        row, peer, ids, gates, cnt = shared.route_plan(t,f['ids'],f['gates'],home,R,E,reverse,l)
        packet = shared.dispatch_pack(t[row],peer,ids,gates,cnt,f['h'][row],home,l)
        ix = torch.searchsorted(keys,t[row]*R+peer)
        rank_home[ix] = shared.prediction(f['h'],ids,gates,p,row)
        for name,values in local_alternatives(f['h'][row],ids,gates,peer,cnt,p,R).items():
            alternatives.setdefault(name,[torch.empty_like(ref_pred),torch.empty_like(ref_pred)])[1][ix]=values
        sends.append((packet,peer))
    rank_y = torch.empty_like(gold); rank_p = torch.empty_like(gold)
    batches = []
    for sender,f in enumerate(files):
        packet = torch.cat([w[peer==sender] for w,peer in sends])
        t,s,_,ids,gates,count,hidden = shared.dispatch_unpack(packet,H)
        ix = torch.searchsorted(keys,t*R+s)
        if len(t):
            rank_y[ix] = shared.private_expert_sum(t,ids,gates,f,E).float()
            rank_p[ix] = shared.prediction(hidden,ids,gates,p)
            for name,values in local_alternatives(hidden,ids,gates,s,count,p,R).items():
                alternatives[name][0][ix]=values
            batches.append(ix)
    return keys, gold, rank_y, ref_pred, rank_p, ref_home, rank_home, batches, groups, active, mask, alternatives

def work(fixture, actual, case, sealed):
    m = json.loads((fixture/'manifest.json').read_text())
    T,R,H,L = (m[k] for k in ['tokens','world','width','layers'])
    reported = json.loads(sealed.read_text())
    assert reported['fixture_sha256'] == shared.file_sha(fixture/'manifest.json')
    metrics = reported['metrics'][case]
    assert metrics['passed'] is False
    base = ROOT/'phase5/dist/fixtures'/m['architecture']
    meta = json.loads(base.with_suffix('.json').read_text())
    assert shared.file_sha(base.with_suffix('.safetensors')) == meta['capture_sha256']
    capture = load(base.with_suffix('.safetensors'))
    a = replace(shared.ARMS[case],ranks=R)
    assert (a.method,a.storage,a.beta) == ('single','q8',.3)
    payload, _, _ = parts4(a,H)
    record = dict(arm=case,world=R,fixture_sha256=reported['fixture_sha256'],
                  verification_report_sha256=shared.file_sha(sealed),capture_sha256=meta['capture_sha256'],
                  gate=metrics,repetitions=[])
    observed = dict(code_bytes=0, parameter_bytes=0, output_elements=0, outside=0, diff2=0., ref2=0.)
    actual_files = {}
    for rep in range(2):
        history_g=Store('q8',T,R,H)
        history_r=Store('q8',T,R,H)
        layers=[]
        alt_state={}
        alt_scores={}
        for l in range(L):
            rel = f'oracle/{case}/{l:02d}.safetensors'
            assert shared.file_sha(fixture/rel)==m['files'][rel]
            goldf=load(fixture/rel)
            paths = [f'rank{i}/r{rep}/{case}/{l:02d}.safetensors' for i in range(R)]
            actual_files.update({p:shared.file_sha(actual/p) for p in paths})
            recv=[load(actual/p) for p in paths]
            goldw=canonical(goldf['wire'],R)
            rankw=canonical(torch.cat([f['wire'] for f in recv]),R)
            rank_output=torch.empty_like(goldf['combined'])
            for i,f in enumerate(recv):rank_output[i::R]=f['combined']
            keys,yg,yr,pg,pr,hpg,hpr,batches,groups,active,remote,alternatives=operands(fixture,m,capture,l,rep==1)
            assert torch.equal(shared.u32(goldw,0)*R+shared.u16(goldw,4),keys)
            hg=history_g.get(keys);hr=history_r.get(keys)
            ug=yg-pg+a.gain*hg;ur=yr-pr+a.gain*hr
            def rank_encode(u):
                w=torch.empty_like(rankw)
                for idx in batches:w[idx]=encode(u[idx],a,keys[idx],l)
                return w
            wg=encode(ug,a,keys,l)
            wr=rank_encode(ur)
            assert torch.equal(wg,goldw) and torch.equal(wr,rankw),(case,l,rep,n_diff(wg,goldw),n_diff(wr,rankw))
            rawg=decode4(wg.numpy(),a,H,l)
            rawr=torch.empty_like(rawg)
            for idx in batches:rawr[idx]=decode4(wr[idx].numpy(),a,H,l)
            history_g.put(keys,a.beta*hg+(1-a.beta)*(ug-rawg))
            history_r.put(keys,a.beta*hr+(1-a.beta)*(ur-rawr))
            local_override=groups.clone();local_override[remote]=rawr+hpr
            composite=torch.zeros(T,H).index_add_(0,active//R,local_override).bfloat16()
            assert torch.equal(composite,rank_output)
            dy=(rank_output.float()-goldf['combined'].float()).abs()
            gy=goldf['combined'];af=gy.abs()
            tol=(af.nextafter(torch.full_like(af,float('inf'))).float()-af.float()).clamp_min(3e-7)+3e-6*af.float().amax(1,keepdim=True)
            bad=torch.where(dy>tol)
            observed['code_bytes'] += n_diff(wr[:,16:16+payload],wg[:,16:16+payload])
            observed['parameter_bytes'] += n_diff(wr[:,16+payload:],wg[:,16+payload:])
            observed['output_elements'] += n_diff(rank_output,gy)
            observed['outside'] += len(bad[0])
            # Mirror the independent verifier's dense canonical decode for its scalar RMS.
            verifier_q=decode4(wr.numpy(),a,H,l)
            observed['diff2'] += float((verifier_q.double()-rawg.double()).square().sum())
            observed['ref2'] += float(rawg.double().square().sum())
            combos={}
            for weight,y in [('gold',yg),('rank',yr)]:
                for pred,p in [('gold',pg),('rank',pr)]:
                    for hist,h in [('gold',hg),('rank',hr)]:
                        ww=rank_encode(y-p+a.gain*h)
                        combos[f'{weight}/{pred}/{hist}']=[n_diff(ww,wg),n_diff(ww,wr)]
            rows=[]
            alt_summary={}
            for name,(asp,ahp) in alternatives.items():
                if name not in alt_state:alt_state[name]=Store('q8',T,R,H)
                bank=alt_state[name]
                score=alt_scores.setdefault(name,[0.,0.,0])
                old=bank.get(keys)
                au=yr-asp+a.gain*old;aw=rank_encode(au)
                aq=torch.empty_like(au)
                for idx in batches:aq[idx]=decode4(aw[idx].numpy(),a,H,l)
                bank.put(keys,a.beta*old+(1-a.beta)*(au-aq))
                ag=groups.clone();ag[remote]=aq+ahp
                ay=torch.zeros(T,H).index_add_(0,active//R,ag).bfloat16()
                count=int(((ay.float()-gy.float()).abs()>tol).sum())
                score[0]+=float((aq.double()-rawg.double()).square().sum())
                score[1]+=float(rawg.double().square().sum());score[2]+=count
                alt_summary[name]=dict(bytes_vs_gold=n_diff(aw,wg),out_of_tolerance=count,
                    sender_prediction_max_vs_gold=magnitude(asp,pg),sender_vs_home=magnitude(asp,ahp))
            for j in torch.where((wg!=wr).any(1))[0].tolist():
                fromraw=lambda buffer: buffer.contiguous().view(torch.float16).float()
                bg=wg[j:j+1];br=wr[j:j+1]
                cg=codec.unpacked(bg[:,16:16+payload].numpy(),a.bits)[0]
                cr=codec.unpacked(br[:,16:16+payload].numpy(),a.bits)[0]
                cd=np.where(cg!=cr)[0];diffs=[]
                # Mirror the exact operand batch and transform used for each packet.
                zg=codec.rotate(ug,a.rot)[j]
                for idx in batches:
                    pos=torch.where(idx==j)[0]
                    if len(pos):
                        zr=codec.rotate(ur[idx],a.rot)[pos[0]];break
                mg=fromraw(bg[:,16+payload:]).flatten();mr=fromraw(br[:,16+payload:]).flatten()
                for k in cd:
                    k=int(k);gi=k//a.group
                    def assignment(z,meta):
                        scale=meta[gi];bias=meta[H//a.group+gi] if a.codec=='offset' else 0.
                        return float((z[k]-bias)/scale)
                    # For symmetric 3-bit the stored code is round(x/s)+3.
                    signed_bias=0 if a.codec=='offset' else (1<<(a.bits-1))-1
                    boundary=(int(cg[k])+int(cr[k]))/2.-signed_bias
                    diffs.append(dict(coordinate=k,group=gi,gold_code=int(cg[k]),rank_code=int(cr[k]),
                                      gold_rotated=float(zg[k]),rank_rotated=float(zr[k]),
                                      gold_assignment=assignment(zg,mg),rank_assignment=assignment(zr,mr),boundary=boundary))
                def prehalf(z,gi):
                    v=z[gi*a.group:(gi+1)*a.group]
                    if a.codec=='sym':return float(v.abs().max()/((1<<(a.bits-1))-1))
                    lo=v.min();width=(v.max()-lo)/((1<<a.bits)-1)
                    init=((v-lo)/width.clamp_min(1e-20)).round().clamp(0,(1<<a.bits)-1)
                    centered=init-init.mean()
                    return float(((v-v.mean())*centered).sum()/centered.square().sum().clamp_min(1))
                parameter_changes=[dict(index=i,kind='scale' if i<H//a.group else 'intercept',
                                        group=i%(H//a.group),gold=float(mg[i]),rank=float(mr[i]),
                                        half_midpoint=(float(mg[i])+float(mr[i]))/2,**(
                                        dict(gold_before_half=prehalf(zg,i),rank_before_half=prehalf(zr,i)) if i<H//a.group else {}))
                                   for i in torch.where(mg!=mr)[0].tolist()]
                rows.append(dict(token=int(keys[j]//R),sender=int(keys[j]%R),home=int(keys[j]//R%R),codes=diffs,parameters=parameter_changes))
            i=int((dy/tol).argmax());peak=dict(token=i//H,dimension=i%H,error=float(dy.flatten()[i]),tolerance=float(tol.flatten()[i]),
                                              gold=float(gy.flatten()[i]),rank=float(rank_output.flatten()[i]))
            layers.append(dict(layer=l,remote=len(keys),group_changed=n_diff(yg,yr),sender_prediction_max=magnitude(pg,pr),
                               sender_home_prediction_max=magnitude(pr,hpr),history_before_changed=n_diff(hg,hr),
                               history_before_max=magnitude(hg,hr),history_after_changed=n_diff(history_g.get(keys),history_r.get(keys)),
                               out_of_tolerance_coordinates=len(bad[0]),largest_output_to_tolerance=peak,
                               rank_encode_with_gold_operands_diff=n_diff(rank_encode(ug),wg),
                               local_arithmetic_interventions=alt_summary,packet_diff=rows,operand_swaps_changed_bytes_vs_gold_and_rank=combos))
        record['repetitions'].append(dict(layers=layers,local_solver_totals={
            k:dict(decoded_relative_rms=(v[0]/v[1])**.5,combined_outside_gate=v[2],
                   within_both_numerical_limits=v[2]==0 and (v[0]/v[1])**.5<=1e-3)
            for k,v in alt_scores.items()}))
    assert observed['code_bytes']==metrics['oracle_code_or_bf16_bytes_different']
    assert observed['parameter_bytes']==metrics['oracle_parameter_bytes_different']
    assert observed['output_elements']==metrics['oracle_bf16_elements_different']
    observed['relative_rmse']=(observed['diff2']/observed['ref2'])**.5
    assert abs(observed['relative_rmse']-metrics['decoded_signal_relative_rmse'])<1e-12
    record['reproduced_rank_artifacts']=actual_files
    record['independent_gate_replay']=observed
    return record

def bucket_software():
    import dist_runner
    old=dist_runner.software
    dist_runner.software=lambda backend:old(backend)|{'phase6/nvidia/diagnosis.py':shared.file_sha(Path(__file__))}

def bucket_command(role):
    """Retest the diagnostic arithmetic in separate ranks with the original distributed runner."""
    import adapter,dist_runner
    assert 'bench' not in sys.argv
    def predict(h,ids,g,p,home_row=None):
        ranks=int(os.environ['WORLD_SIZE']);step=len(p['b'])//ranks
        count=(g!=0).sum(1)
        used=torch.arange(g.shape[1],device=g.device)[None,:]<count[:,None]
        # Require the diagnostic fixture's positive, contiguous active gate prefix.
        assert torch.equal(g>0,used) and bool((count>0).all())
        sender=ids[:,0]//step
        assert bool((ids[used]//step==sender[:,None].expand_as(ids)[used]).all())
        return same_count_blocks(h if home_row is None else h[home_row],ids,g,sender,count,p,ranks)
    def register_buckets():
        register();bucket_software()
        dist_runner.prediction=predict
    adapter.register=register_buckets
    sys.argv[1]=role
    adapter.main()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--fixture',type=Path,nargs=2,required=True,metavar=('WORLD2','WORLD8'))
    p.add_argument('--actual',type=Path,nargs=2,required=True,metavar=('WORLD2','WORLD8'))
    p.add_argument('--reports',type=Path,nargs=2,metavar=('WORLD2','WORLD8'),
                   default=[HERE/'full_gloo2.json',HERE/'full_gloo8.json'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--retested',type=Path,nargs=2,metavar=('WORLD2','WORLD8'))
    args=p.parse_args();torch.set_num_threads(1);register()
    cases=['shared32_wide_single','shared32_p3_single']
    result=[work(f,r,a,report) for f,r,a,report in zip(args.fixture,args.actual,cases,args.reports)]
    if args.retested:
        bucket_software()
        module=importlib.util.spec_from_file_location('rect6_bucket_verify',ROOT/'phase5/dist/verify.py')
        verifier=importlib.util.module_from_spec(module);module.loader.exec_module(verifier)
        for fixture,folder,case,record in zip(args.fixture,args.retested,cases,result):
            report=verifier.check(fixture,folder)
            assert report['backend']=='gloo' and set(report['cases'])=={case,'grouped_bf16','shared32_plain','fp32_predict','fp32_residual','zero_gain'}
            record['isolated_bucket_retest']=dict(passed=report['passed'],world=report['world'],source=report['source_sha256'],
                fixture_sha256=report['fixture_sha256'],metrics=report['metrics'],
                rank_result_sha256=[shared.file_sha(folder/f'rank{i}.json') for i in range(report['world'])])
    args.output.write_text(json.dumps(dict(backend='isolated rank Gloo evidence, CPU diagnostic replay',torch=str(torch.__version__),
         intervention_order='group/prediction/history; byte differences [versus gold, versus actual]; actual rank codec batching',
         source_sha256=shared.file_sha(Path(__file__)),cases=result),indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    if sys.argv[1:2] in (['bucket-rank'],['bucket-verify']):
        bucket_command('trace' if sys.argv[1]=='bucket-rank' else 'verify')
    else:main()
