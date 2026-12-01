"""Independent consistency checks for the device timing sample matrix and real-model evidence."""
import argparse,csv,hashlib,json,math,tempfile,sys
from pathlib import Path
import numpy as np
from summarize import HERE,R,OLD,read
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert abs(a-b)<1e-8*max(abs(a),abs(b),1e-8),(a,b)
def verify(complete):
    root=HERE.parents[1];row=read(R/'packet_checks.json');assert row['passed'] and len(row['rows'])==24
    for rel,digest in row['hashes'].items():assert sha(root/rel)==digest
    p5=read(OLD/'sha256.json')
    for name in ('metal/codec.metal','metal/cases.py','metal/resident_granite.py','metal/runtime.mm','metal/backend.py'):
        assert p5['sha256'][name]==sha(OLD/name)
    for k in row['rows']:
        assert k['external_reference_comparable'] and sum(k['external_wire'].values())==0 and k['external_output']['changed']==0
        assert k['all_sender_packets_history_equal']
        assert not k['arm'].startswith('shared32') or k['independent_sender_and_owner_agree'] and k['permuted_arrivals_checked']
    isolate=read(R/'isolation.json');assert isolate['hashes']==row['hashes']
    for s in isolate['rows']:assert s['empty_exact'] and s['reset_exact'] and s['unchanged_distinct_tokens']==5 and s['repeat_changed_packets']>0
    a=read(R/'attribution.json');assert a['same_mps_storage'] and a['storage_offset_elements']==2 and a['outside_view_unchanged']
    summary=list(csv.DictReader((R/'kernel_summary.csv').open()));assert len(summary)==72
    nraw=0
    for b in ['native','mps']:
        for m in ['olmoe','granite']:
            for n in (8,96,1024,4096):
                d=read(R/f'{b}-{m}-{n:04}.json');arms=set(d['paths'])
                assert (d.get('sources') or d.get('source'))==row['hashes']
                assert len(d['order'])==25 and all(set(s)==arms and len(s)==len(arms) for s in d['order'])
                for arm,values in d['paths'].items():
                    s=[s for s in summary if (s['backend'],s['model'],s['arm'],int(s['messages']))==(b,m,arm,n)]
                    assert len(s)==1
                    for key,col in [('device_us','median_gpu_us'),('sync_host_us','median_sync_host_us')]:
                        v=values[key];assert len(v['raw'])==25 and all(x>0 and np.isfinite(x) for x in v['raw'])
                        close(float(s[0][col]),np.quantile(v['raw'],.5));close(v['p95'],np.quantile(v['raw'],.95))
                    denom=next(v for k,v in d['paths'].items() if k.startswith('rotated2'))
                    close(float(s[0]['ratio']),np.median(values['device_us']['raw'])/np.median(denom['device_us']['raw']))
                    nraw+=25
    result=dict(passed=True,stage='complete' if complete else 'kernels',verified_historical_metal_manifest=sha(OLD/'sha256.json'),
                parsed_kernel_timing_cells=len(summary),raw_paired_path_measurements=nraw,real_trace_returns=sum(q['messages'] for q in row['rows']),
                repeated_token_sender_visits=sum(q['revisits'] for q in row['rows']))
    if complete:
        raw=read(R/'run.json');probe=read(R/'probe.json');assert raw['sources']==probe['sources'] and raw['passed'] and raw['layers']==24
        for p,dig in raw['sources'].items():
            f=(root/p if '/' in p else OLD/'metal/resident_granite.py' if p=='prior_resident' else HERE/p)
            assert sha(f)==dig
        assert len(raw['timing'])==2 and len(raw['quality'])==12 and len({d['document'] for d in raw['quality']})==12
        count=0
        for d in raw['timing']:
            assert len(d['orders'])==d['repeats']==9 and all(set(k)==set(raw['arms']) for k in d['orders'])
            assert set(d['samples'])==set(raw['arms'])
            for k,v in d['samples'].items():
                assert len(v)==9
                for t in v:
                    assert len(t['step_ms'])==len(t['generated'])==3 and all(x>0 and np.isfinite(x) for x in t['step_ms'])
                    assert t['request_ms']>=sum(t['step_ms'])-0.1
                    if k.split('/')[1] in ('same','rank','gemm_rank'):assert not t['legacy_copies']
                    count+=1
        for d in raw['quality'][:2]:
            s=d['scores'];i=s['instrumented/native']
            assert i['maxlogit']==i['changes']==0 and i['matched_greedy']==3
            for arm in ('grouped_bf16','rotated2','shared32_single'):
                direct=s[arm+'/same'];staged=s[arm+'/staged']
                assert direct['maxlogit']==direct['changes']==0 and direct['greedy']==staged['greedy'] and direct['prefill_return_B']==staged['prefill_return_B']
        result.update(measured_full_model_requests=count,dev_documents=12,source_files=raw['sources'])
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kernels-only',action='store_true');a=p.parse_args();result=verify(not a.kernels_only)
    dest=R/('kernel_audit.json' if a.kernels_only else 'audit.json');dest.write_text(json.dumps(result,indent=2)+'\n');print(result['stage'],'passed')
