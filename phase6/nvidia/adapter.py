"""Use the original rank-isolated oracle, transport and sharded model entry points with Phase 6 codecs."""
import argparse,json,os,sys
from pathlib import Path
from dataclasses import replace
import torch
from device_codec import HERE,ROOT,P5,MODES,Phase6Codec,build_id,sha
sys.path.insert(0,str(P5/'dist'))
import shared,dist_runner,cuda_codec
from study4 import fitted,wide,cr,single,dual
from wire4 import Arm4
from cuda_codec import CudaCodec as Base
ALIASES={('shared32_'+k if mode.predictive else k):k for k,mode in MODES.items()}
def register():
    for name,key in ALIASES.items():
        cfg=MODES[key]
        a=wide if cfg.symmetric else replace(fitted,bits=cfg.bits,group=cfg.group,rot=cfg.rotation)
        if cfg.history==1:a=single(a,cfg.beta)
        if cfg.history==2:a=dual(a)
        if cfg.predictive:a=replace(a,prediction='shared32')
        shared.ARMS[name]=a
    shared.ARMS['shared32_single_owner']=shared.ARMS['shared32_single']
    import owner
    original_stage=dist_runner.stage
    def stage(codec,name,*args,**kwargs):
        fn=owner.stage if name=='shared32_single_owner' else original_stage
        return fn(codec,name,*args,**kwargs)
    dist_runner.stage=stage
    old=dist_runner.software
    def version(backend):
        return old(backend)|build_id()|{'phase6/nvidia/adapter.py':sha(__file__),'phase6/nvidia/owner.py':sha(HERE/'owner.py')}
    dist_runner.software=version
    def codec(name,*args,**kwargs):
        if name in ALIASES:
            gain=kwargs.pop('gain',None);assert gain is None
            return Phase6Codec(ALIASES[name],*args,**kwargs)
        return Base('shared32_single' if name=='shared32_single_owner' else name,*args,**kwargs)
    cuda_codec.CudaCodec=codec
def main():
    p=argparse.ArgumentParser(add_help=False);p.add_argument('role',choices=['prepare','trace','verify','live','link'])
    p.add_argument('--p6-device-gates',type=Path)
    v,rest=p.parse_known_args();sys.argv=[sys.argv[0],*rest]
    register()
    if v.role in ('trace','live','link') and 'nccl' in rest:
        if not v.p6_device_gates:raise ValueError('Missing --p6-device-gates from real Phase 6 GPU launches')
        local=int(os.environ['LOCAL_RANK']);dev=torch.device('cuda',local)
        check=json.loads((v.p6_device_gates/f'gpu{local}.json').read_text())
        assert check['passed'] and check['backend']==str(dev) and check['source']==build_id()
        assert check['gpu']==torch.cuda.get_device_name(dev) and check['sm']==list(torch.cuda.get_device_capability(dev)) and check['torch']==str(torch.__version__)
    if v.role=='trace':return dist_runner.main()
    # Load by explicit path because several immutable phases have modules named verify.
    import importlib.util
    name={'live':'inference'}.get(v.role,v.role)
    spec=importlib.util.spec_from_file_location('rect_ep_'+name,P5/'dist'/f'{name}.py')
    mod=importlib.util.module_from_spec(spec)
    if v.role=='live':
        # Preserve the complete frozen model/metric path. Benchmarks can now place
        # grouped BF16 anywhere in a randomized block. Quality still starts with it.
        src=Path(spec.origin).read_text()
        order='cases=list(dict.fromkeys(["grouped_bf16",*v.candidate]+([] if bench else ["fp32_residual"])))'
        assert src.count(order)==1
        src=src.replace(order,'cases=list(dict.fromkeys(v.candidate if bench else ["grouped_bf16",*v.candidate,"fp32_residual"]))')
        exec(compile(src,spec.origin,'exec'),mod.__dict__)
    else:spec.loader.exec_module(mod)
    if v.role=='verify':
        p=argparse.ArgumentParser()
        for key in ('fixture','out','report'):p.add_argument('--'+key,type=Path,required=True)
        p.add_argument('--eligible-report',type=Path)
        a=p.parse_args();torch.set_num_threads(1);report=mod.check(a.fixture,a.out)
        shared.save_json(a.report,report)
        if a.eligible_report:
            metrics=report['metrics'];passed=[k for k,v in metrics.items() if v['passed']]
            controls={'grouped_bf16','fp32_residual','fp32_predict','zero_gain'}
            if not controls.issubset(passed):raise SystemExit('Required uncompressed or endpoint control failed')
            subset=report|dict(passed=True,cases=passed,metrics={k:metrics[k] for k in passed},complete_audit_sha256=sha(a.report),
                rejected=[k for k in metrics if k not in passed],policy='Per-arm immutable parity thresholds; only passing methods may be timed.')
            shared.save_json(a.eligible_report,subset)
        elif not report['passed']:raise SystemExit('Independent rank-level parity failed')
        return
    return mod.main()
if __name__=='__main__':main()
