from dataclasses import replace
from core9 import *
sys.path.insert(0,str(ROOT/'phase8/codec'))
import live,torch
from prediction import grouped
@torch.inference_mode()
def run(m):
    torch.set_num_threads(2)
    D,W=live.DEPTH[m],live.WIDTH[m];E=64 if m=='olmoe' else 32
    arm=replace(live.prior.fitted,bits=4,group=64,rot=0)
    weights=live.WEIGHTS if m=='olmoe' else live.prior.granite_weights
    totals=np.zeros((D,3))
    for p in sorted((H.parent/'fp8_entropy/captures'/m).glob('*.npz')):
        dst=H/'sensitivity'/m/(p.stem+'.json')
        if not dst.exists():
            s=np.zeros_like(totals)
            with np.load(p) as data:
                for l in range(D):
                    prefix=f'{l:02}_';preds={}
                    for k in data.files:
                        if k.startswith(prefix+'dispatch'):
                            r,g,x,ids,gate,_=live.packets.legacy.decode(data[k],l,W,E)
                            pred=grouped(x,ids,gate,weights('shared32',l),torch.arange(len(r)),g)
                            preds.update(zip((r*8+g).tolist(),pred))
                    for k in data.files:
                        if not k.startswith(prefix+'combine'):continue
                        r,g,y,*_=live.packets.legacy.decode(data[k],l,W,E,True);y=y.float()
                        pred=torch.stack([preds[key] for key in (r*8+g).tolist()])
                        s[l,2]+=y.double().square().sum().item()
                        for a,base in enumerate((0,pred)):
                            q=live.DECODE(live.ENCODE(y-base,arm,r,g,l),arm,W,l)
                            s[l,a]+=(q.float()+base-y).double().square().sum().item()
            save(dst,s.tolist())
        totals+=read(dst)
    errors=totals[:,:2]/totals[:,2,None];order=np.argsort(errors.min(1))
    schedules={}
    for n in (1,2,3,4,6,8):
        layers=live.baselines(m)['fp8_fp8'].copy()
        for l in order[:n]:layers[l]=live.layer_spec('fp8','fit4',bool(errors[l,1]<errors[l,0]))
        schedules[str(n)]=layers
    save(H/'sensitivity'/(m+'.json'),dict(errors=errors.tolist(),order=order.tolist(),schedules=schedules))
if __name__=='__main__':
    for m in ('olmoe','granite'):run(m)
