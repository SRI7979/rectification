"""Independently aggregate the low-level gates, separating compilation, host, and device evidence."""
import argparse
import hashlib
import json
from pathlib import Path
from safetensors import safe_open

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(Path(p).read_text())


def facts():
    checks={}
    for f in ('offline.json','sum_probe.json'):
        x=read(HERE/f);assert all(sha(ROOT/p)==v for p,v in x['source'].items())
    probe=read(HERE/'sum_probe.json')['results']
    assert {k:v['rows'] for k,v in probe.items()}=={'32':512,'64':512}
    assert all(v['different_by_vector_width']['4']==0 for v in probe.values())
    checks['synthetic_rows']=sum(v['rows'] for v in probe.values())
    checks['historical_eight_lane_differences']=sum(v['different_by_vector_width']['8'] for v in probe.values())
    mods=read(HERE/'offline.json')['modules']
    triples={'encode_returns','decode_returns','combine_returns'}
    assert all(set(k['entries'])==triples and len(k['source'])==len(k['ptx'])==64 for k in mods)
    records={a:{(m['bits'],m['group'],m['history'],m['rot']) for m in mods if m['sm']==a} for a in ('sm_80','sm_90')}
    assert records['sm_80']==records['sm_90'] and len(mods)==2*len(records['sm_80'])
    checks['ptx_modules']=len(mods)
    g=read(HERE/'golden/manifest.json')
    assert sha(HERE/'golden.py')==g['source'] and all(sha(ROOT/k)==v for k,v in g['oracle_sources'].items())
    checks['pinned_apple_golden_cases']={}
    for m,c in g['cases'].items():
        assert c['file_sha256']==sha(HERE/'golden'/f'{m}.safetensors') and c['metadata']['layers']==[2,3]
        checks['pinned_apple_golden_cases'][m]=c['metadata']['tested_pairs']
    diag=read(HERE/'diagnosis.json')
    assert diag['source']==sha(HERE/'diagnose.py') and all(sha(ROOT/k)==v for k,v in diag['ordered'].items())
    for case in diag['results']:
        model=case['architecture'];path=HERE/'golden'/f'{model}.safetensors'
        with safe_open(path,framework='numpy') as fixture:
            for record in case['differences']:
                layer=record['layer'];row=record['row'];col=record['byte']
                assert record['actual']!=record['expected']
                assert int(fixture.get_tensor(f'{layer}/wire')[row,col])==record['expected']
                assert int(fixture.get_tensor(f'{layer}/token')[row])==record['token']
                assert int(fixture.get_tensor(f'{layer}/sender')[row])==record['sender']
    checks['historical_differences']=[{k:e[k] for k in ('field','group','token','sender','layer','byte')}
                                      for m in diag['results'] for e in m['differences']]
    return checks


def collect(report):
    p=Path(report);x=read(p)
    assert all(sha(ROOT/k)==v for k,v in x['source'].items())
    out={}
    for model,record in x['results'].items():
        post={};panels=record['panels'];names=set(panels[0]['arms'])
        assert len(panels)==4 and len(names)==14
        assert [p['fixture']['layers'] for p in panels]==[[0,1],[0,1],[2,3],[12,13] if model=='olmoe' else [20,21]]
        for row in panels:
            assert names==set(row['arms']) and row['fixture']['tested_pairs']>0
        for name in sorted(names):
            failed=[];tot=0;maxscale=0.;maxdr=0.;edges=0
            for row in panels:
                fixture=row['fixture']
                for c in row['arms'][name]:
                    if 'hard_failure' in c:
                        assert not c['strict_layer_pass'];failed.append(dict(layers=fixture['layers'],failure=c['hard_failure']))
                        continue
                    tot+=c['output_elements'];maxdr=max(maxdr,c['decoded_relative_rms']);maxscale=max(maxscale,c['bank_relative_rms']);edges+=fixture['tested_pairs']
                    ok=c['decoded_relative_rms']<=.001 and c['bank_relative_rms']<=.12 and c['outside_model_tolerance']==0
                    assert ok==c['strict_layer_pass'] and c['layer'] in fixture['layers']
                    if c['bytes_different'] or not ok:
                        failed.append(dict(layers=fixture['layers'],actual_layer=c['layer'],different_bytes=c['bytes_different'],
                                           outside_model_tolerance=c['outside_model_tolerance'],decoded_rms=c['decoded_relative_rms'],
                                           bank_rms=c['bank_relative_rms']))
            post[name]=dict(pass_all=not failed,checked_output_elements=tot,tested_packet_instances=edges,
                            max_decoded_relative_rms=maxdr,max_bank_relative_rms=maxscale,failures=failed)
        assert set(record['eligible'])=={k for k,v in post.items() if v['pass_all']}
        assert set(record['rejected'])==names-set(record['eligible'])
        out[model]=post
    return dict(backend=x['backend'],scope=x['scope'],source_report_sha256=sha(p),results=out)


def main():
    p=argparse.ArgumentParser();p.add_argument('--host',type=Path);p.add_argument('--golden-check',type=Path)
    p.add_argument('--output',type=Path);a=p.parse_args()
    result=dict(preparation=facts())
    if a.host:
        assert a.golden_check
        v=read(a.golden_check)
        assert v['source']==read(a.host)['source'] and v['challenge_sha256']==sha(HERE/'golden.py')
        assert v['golden_manifest_sha256']==sha(HERE/'golden/manifest.json')
        assert all(k['passed']==(k['wire_differences']==k['output_outside_model_tolerance']==0 and k['decoded_relative_rms']<=.001 and
               k['bank_relative_rms']<=.12 and k['same_golden_packet_decode']) for m in v['results'].values() for k in m)
        assert v['passed']==all(k['passed'] for m in v['results'].values() for k in m)
        result.update(full=collect(a.host),pinned_device=v['device'],pinned_passed=v['passed'],pinned_sha256=sha(a.golden_check))
    if a.output:
        with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps(result['preparation'],indent=2))


if __name__=='__main__':main()
