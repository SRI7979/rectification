"""Independent reaggregation, entropy-free byte invariants and development split checks."""
from pathlib import Path
import json
import math
import hashlib
from collections import defaultdict
import numpy as np
from shared import HERE,OUT,P4,filehash,read,write
from live_api import wire_test,provenance
from layer import ARMS
from granite import NAMES
from safetensors import safe_open
from transformers import AutoTokenizer
from shared import GRANITE

def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-11)
def check():
    deps=provenance();fit=read(OUT/'fit.json');fixed=read(OUT/'fixed.json');results={}
    assert set(fit['artifacts'])=={f'{l:02}.safetensors' for l in range(16)}
    assert all(filehash(HERE/'weights'/k)==v for k,v in fit['artifacts'].items())
    assert all(r['gate_exact'] and r['top8_exact'] for r in fit['layers']) and len(fit['layers'])==16
    ds=read(P4/'results/dev.json')['items'];train=read(P4/'results/fit.json')['items'];assert len(ds)==12 and len(train)==48
    assert set(r['cluster'] for r in train).isdisjoint(r['cluster'] for r in ds)
    assert fit['source']==filehash(HERE/'routefit.py') and fit['fit_sha256']==filehash(P4/'results/fit.json')
    assert fixed['fit']==filehash(OUT/'fit.json') and fixed['source']==filehash(HERE/'fixed.py')
    p=read(OUT/'parity.json');actual=wire_test()
    assert p['sources']==deps and all(p['results'][k]==v for k,v in actual.items())
    assert all(v['max_abs']==0 and v['changed_route_sets']==0 and v['reference_dispatch_B']==v['actual_dispatch_B'] and v['reference_return_B']==v['actual_return_B'] for k,v in p['results'].items() if 'grouped' in k or 'single' in k)
    ic=read(OUT/'intervention_check.json');assert ic['source']==filehash(HERE/'intervention_check.py')
    assert all(filehash(HERE/k)==v for k,v in ic['implementation'].items())
    assert ic['result']['changed_local_slots']==0 and ic['result']['changed_remote_slots']==ic['result']['remote_slots']==34
    out=read(OUT/'summary.json');armmap={a.name:a for a in ARMS}
    for model,stats in out['by_model'].items():
        granite=model=='granite';width=1024 if granite else 2048;L=24 if granite else 16;vocab=49152 if granite else 50304
        if granite:
            parity=read(OUT/'granite-parity.json')
            assert parity['source']==filehash(HERE/'granite.py') and all(v['max_abs']==0 and v['changed_routes']==0 for v in parity['checks'].values())
            tok=AutoTokenizer.from_pretrained(GRANITE,local_files_only=True)
            seq=[tok(d['text'],add_special_tokens=False)['input_ids'][:64] for d in ds]
        else:seq=[d['ids'][:64] for d in ds]
        req=set(NAMES if granite else armmap);records=defaultdict(list);assert set(stats['absolute'])==req
        depth=defaultdict(lambda:np.zeros((4,2)))
        for i in range(3):
            file=('granite-dev-' if granite else 'dev-')+str(i)+'.json';raw=read(OUT/file)
            assert filehash(OUT/file)==stats['raw_sources'][file] and raw['sources']==(deps|{'granite.py':filehash(HERE/'granite.py')} if granite else deps)
            assert raw['source_documents']==filehash(P4/'results/dev.json')
            assert set(raw['rows'])==req
            for name,data in raw['rows'].items():
                layers=data['layers'];cfg=armmap[name];assert len(layers)==(0 if name=='native' else L)
                if cfg.home!='match' or cfg.both_bf16:
                    for l,row in enumerate(layers):
                        depth[name][4*l//L]+=np.array([sum(row[k]) for k in ('mismatch_sse','quantization_sse')])
                for j,r in enumerate(data['items']):
                    ix=4*i+j;length=len(seq[ix]);assert (r['id'],r['cluster'])==(ds[ix]['id'],ds[ix]['cluster'])
                    assert r['tokens']==length-1 and r['routes']==length*L and r['nlogits']==(length-1)*vocab
                    records[name].append(r)
                    for f in ('messages','dispatch_bytes','return_bytes','mismatch_sse','signal_sse','prediction_sse','return_error_sse','quantization_sse','prediction_signal_sse'):
                        close(r[f],sum(row[f][j] for row in layers))
                    if name=='native':continue
                    fmt=cfg.dispatch
                    disp_common=16+(2*width if fmt=='bf16' else width+2*width//128)+(16 if cfg.predictor=='paid' else 0)
                    ret=16+({'grouped':2*width,'fp8':width+2*width//128}.get(cfg.returns,3*width//8))
                    for l,row in enumerate(layers):
                        msgs=int(row['messages'][j]);sl3=int(row['dispatch_bytes'][j])-msgs*disp_common
                        assert sl3%3==0 and msgs<=sl3//3<=msgs*8 and sl3//3<=length*8
                        assert row['return_bytes'][j]==msgs*ret
                        if cfg.home=='match':assert row['mismatch_sse'][j]==0
                        if name=='bf16_home_injected' and row['prediction_signal_sse'][j]>0:
                            np.testing.assert_allclose(row['mismatch_sse'][j]/row['prediction_signal_sse'][j],.01,rtol=2e-6)
        assert set(depth)==set(stats['mismatch_over_quant_by_depth_quarter'])
        for k,v in depth.items():close(stats['mismatch_over_quant_by_depth_quarter'][k],np.sqrt(v[:,0]/v[:,1]))
        rng=np.random.default_rng(63107);indices=rng.integers(0,12,(16000,12))
        counts=np.stack([np.bincount(ind,minlength=12) for ind in indices]);counts=np.vstack((np.ones(12),counts))
        draws={}
        for name,rec in records.items():
            arr=lambda key:np.asarray([v[key] for v in rec],dtype=np.float64)
            ratio=lambda k,n:(counts@arr(k))/(counts@arr(n))
            d=dict(nll=ratio('nll_sum','tokens'),acc=ratio('correct','tokens'),logit_rmse=np.sqrt(ratio('logit_sse','nlogits')),changes=ratio('route_changed','routes'))
            d['ppl']=np.exp(d['nll']);draws[name]=d
            for f,z in d.items():
                est=stats['absolute'][name]['metrics'][f];close([est['point'],est['low'],est['high']],[z[0],*np.percentile(z[1:],[2.5,97.5])])
        for k,pairs in stats['paired'].items():
            assert set(pairs)==req-{k}
            for other,metrics in pairs.items():
                assert set(metrics)=={'nll','acc','changes','logit_rmse'}
                for f,estimate in metrics.items():
                    diff=draws[k][f]-draws[other][f]
                    close([estimate['point'],estimate['low'],estimate['high']],[diff[0],*np.percentile(diff[1:],[2.5,97.5])])
        results[model]=dict(articles=12,arms=len(req),paired_contrasts=len(req)*(len(req)-1),all_article_arm_records=len(req)*12)
    greedy=read(OUT/'greedy.json');assert greedy['sources' if 'sources' in greedy else 'source']==deps
    assert greedy['documents']==[d['id'] for d in ds[:2]] and all(len(v)==2 and all(len(s)==4 for s in v) for v in greedy['generations'].values())
    assert set(out['by_model'])=={'olmoe','granite'}
    gg=read(OUT/'granite-greedy.json')
    assert gg['sources']==deps|{'granite.py':filehash(HERE/'granite.py')} and gg['source_documents']==filehash(P4/'results/dev.json')
    gt=AutoTokenizer.from_pretrained(GRANITE,local_files_only=True)
    assert gg['documents']==[d['id'] for d in ds[:2]] and gg['prefixes']==[gt(d['text'],add_special_tokens=False)['input_ids'][:24] for d in ds[:2]]
    assert set(gg['generations'])=={'native','bf16_grouped','bf16_shared32_single','fp8_grouped','fp8_fp8','fp8_shared32_single','fp8_original_home'}
    assert all(len(v)==2 and all(len(s)==4 and all(0<=t<49152 for t in s) for s in v) for v in gg['generations'].values())
    transport=read(OUT/'transport-gloo.json');manifest=read(HERE/'transport-fixture/oracle.json')
    assert transport['passed'] and transport['source']==filehash(HERE/'transport.py') and transport['fixture']==filehash(HERE/'transport-fixture/oracle.json')
    for rank,record in enumerate(transport['ranks']):
        assert record['rank']==rank and record['backend']=='gloo' and record['device']=='cpu'
        home=manifest['cases'][str(rank)];peer=manifest['cases'][str(1-rank)]
        assert home['local_inputs']==filehash(HERE/'transport-fixture'/f'home{rank}.safetensors')
        tests=record['measurements'];assert [t['scenario'] for t in tests]==['normal','reverse','empty_source1']
        for i,z in enumerate(tests):
            assert z['tx_bytes']==(0 if rank==1 and i==2 else sum(t['size'] for t in home['expected']))
            assert z['rx_bytes']==(0 if rank==0 and i==2 else sum(t['size'] for t in peer['expected']))
        assert tests[0]['received_sha256']==peer['complete']
    timing=read(OUT/'timing.json')
    for k,dig in timing['sources'].items():assert filehash(HERE/k)==dig
    for row in timing['records']:
        for k,v in row['raw_us'].items():
            assert len(v)==12 and min(v)>0;close(np.percentile(v,[50,95]),row['quantiles_us'][k])
    for name,ls in fixed['observations'].items():
        assert len(ls)==16 and all(z['endpoint_max']==0 for z in ls)
        for i,z in enumerate(ls):
            base=fixed['observations']['bf16_fitted'][i]
            assert z['messages']==base['messages'] and z['signal_sse']==base['signal_sse']
            extra=16 if name=='bf16_paid' else 0
            close(np.array(z['dispatch_bytes'])-base['dispatch_bytes'],np.array(z['messages'])*extra)
    from secondary import design,DEST,NAMES as sf_names
    lock=read(DEST/'freeze.json');assert lock==design()
    fresh=read(DEST/'summary.json');assert fresh['freeze']==filehash(DEST/'freeze.json')
    assert fresh['report_source']==filehash(HERE/'secondary_report.py') and set(fresh['arms'])==set(sf_names)
    raw={k:[] for k in sf_names}
    for i in range(6):
        d=read(DEST/f'batch{i}.json');assert d['freeze']==fresh['freeze'] and set(d['arms'])==set(sf_names)
        for k in raw:raw[k].extend(d['arms'][k])
    counts=np.random.default_rng(63148).integers(0,48,(16000,48));weights=np.stack([np.bincount(c,minlength=48) for c in counts])
    coeff=2.0117405137297655;close(fresh['student_975'],coeff)
    metrics={}
    for k,data in raw.items():
        assert [r['id'] for r in data]==lock['documents'] and [r['cluster'] for r in data]==lock['clusters']
        val=lambda f:np.array([r[f] for r in data])
        assert (val('tokens')==63).all() and (val('nlogits')==63*50304).all() and (val('routes')==16*64).all()
        a=dict(nll=val('nll_sum')/63,accuracy=val('correct')/63,routing=val('route_changed')/(16*64),
               dispatch=val('dispatch_bytes')/63,returns=val('return_bytes')/63)
        a['total']=a['dispatch']+a['returns'];metrics[k]=a
        for field,vec in a.items():close(fresh['arms'][k][field],np.mean(vec))
        close(fresh['arms'][k]['ppl'],np.exp(a['nll'].mean()))
        close(fresh['arms'][k]['logit_rmse'],np.sqrt(val('logit_sse').sum()/val('nlogits').sum()))
    for k,src in metrics.items():
        for ref,v in metrics.items():
            if k==ref:continue
            summary=fresh['paired'][k][ref]
            for field in src:
                delta=src[field]-v[field];mean=delta.sum()/48;se=np.sqrt(np.sum((delta-mean)**2)/(48*47))
                close(summary[field]['mean'],mean);close(summary[field]['upper_975'],mean+coeff*se)
                close(summary[field]['paired95_bootstrap'],np.percentile(weights@delta/48,[2.5,97.5]))
    pair=fresh['paired']['fp8_fp8']['bf16_shared32_single']
    assert fresh['primary_secondary_joint_pass']==all(pair[f]['upper_975']<0 for f in ('nll','total'))
    write(OUT/'verification.json',dict(passed=True,models=results,wire=actual,source=filehash(HERE/'verify.py'),
        summary=filehash(OUT/'summary.json'),fresh_secondary=filehash(DEST/'summary.json'),fresh_records=48*5,fixed_arms=5))
if __name__=='__main__':check()
