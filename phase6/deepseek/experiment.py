"""Pinned DeepSeek-V2-Lite BF16 single-device quality harness and small publisher-code parity test."""
import argparse,hashlib,json,os,struct,sys,tempfile
from pathlib import Path
from types import MethodType
from contextlib import ExitStack
from unittest.mock import patch
import torch
from safetensors.torch import load_file,save_file
from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer
from transformers.dynamic_module_utils import get_class_from_dynamic_module
import transformers.pytorch_utils as pytorch_utils
from packaging.version import Version
# The pinned publisher imports this removed version flag solely for FX wrapping.
if not hasattr(pytorch_utils,'is_torch_greater_or_equal_than_1_13'):
    pytorch_utils.is_torch_greater_or_equal_than_1_13=Version(torch.__version__.split('+')[0])>=Version('1.13')
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1];sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/'phase6/quality'))
from run_quality import ARMS
import historical_control  # Registers the frozen Phase 3 higher-rate family.
from common import Store
from wire4 import encode4,decode4
META=json.loads((HERE/'manifest.json').read_text())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):
    p.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile("w",dir=p.parent,delete=False) as f:
        json.dump(v,f,indent=2,allow_nan=False);f.write("\n")
    os.replace(f.name,p)
def validate(directory,full):
    for file in ('config.json','configuration_deepseek.py','modeling_deepseek.py','model.safetensors.index.json'):
        assert sha(directory/file)==META[file][1],file
    if full:
        for name,(_,digest) in META['tokenizer_and_generation_files'].items():assert sha(directory/name)==digest,name
        for name,s in META['shards'].items():
            assert (directory/name).stat().st_size==s['size'] and sha(directory/name)==s['oid'],name
def raw_slots(block,h,ids):
    k=ids.shape[1];order=ids.flatten().argsort();x=h[order//k];counts=ids.flatten().bincount(minlength=len(block.experts)).tolist()
    chunks=[expert(v) for expert,n,v in zip(block.experts,counts,x.split(counts)) if n]
    out=torch.empty((order.numel(),h.shape[-1]),dtype=h.dtype,device=h.device)
    out[order]=torch.cat(chunks)
    return out.reshape(*ids.shape,-1)
def predict(x,ids,g,w):
    z=x.float()@w['V'].float()
    mix=torch.bmm(z.expand(len(ids),1,-1),w['C'][ids].float()).squeeze(1)
    return (g@w['b'][ids].float())+(g@mix)@w['U'].float()
def endpoints(h,ids,g,token,send,layer,w,other):
    # DeepSeek gate weights are FP32. Serialize their exact bytes, even for small gates.
    header=struct.pack('<IHHHBBI',token,send,token%8,layer,len(ids),1,h.numel())
    buf=header+h.contiguous().view(torch.uint8).numpy().tobytes()+bytes(ids.tolist())+g.contiguous().view(torch.uint8).numpy().tobytes()
    t,s,home,l,k,fmt,width=struct.unpack_from('<IHHHBBI',buf)
    assert (t,s,home,l,k,fmt,width)==(token,send,token%8,layer,len(ids),1,h.numel())
    data=torch.frombuffer(bytearray(buf[16:]),dtype=torch.uint8);n=2*width
    x=data[:n].clone().view(torch.bfloat16);ei=data[n:n+k].long();weights=data[n+k:].clone().view(torch.float32)
    assert torch.equal(x,h) and torch.equal(ids,ei) and torch.equal(weights,g)
    if w is None:return None,None,len(buf)
    return predict(x[None],ei,weights,other),predict(h[None],ids,g,w),len(buf)

class Pass:
    def __init__(self,mode,weights=None,captures=None):
        self.mode=mode;self.refs=weights or {};self.recv={i:{k:v.clone() for k,v in w.items()} for i,w in self.refs.items()}
        self.captures=captures;self.stores=[];self.routes=[];self.return_B=self.dispatch_B=0;self.max_mismatch=0.
    def apply(self,block,x,ids,g,layer):
        self.routes.append(ids.flatten(0,-2).detach().cpu())
        raw=raw_slots(block,x,ids);h=x.detach().cpu();ident=ids.cpu().long();weight=g.cpu().float()
        if self.captures is not None:self.captures.setdefault(layer,[]).append((h,ident,weight,raw.detach().cpu()))
        if self.mode=='instrumented':
            return (raw.to(g.dtype)*g.unsqueeze(-1)).sum(1).to(raw.dtype)
        a=ARMS[self.mode];n,k=ident.shape;d=h.shape[-1]
        owners=ident//(len(block.experts)//8);keys,inv=(torch.arange(n)[:,None]*8+owners).flatten().unique(return_inverse=True)
        y=torch.zeros(len(keys),d).index_add_(0,inv,(raw.float().cpu()*weight[...,None]).flatten(0,1)).bfloat16().float()
        remote=torch.where(keys%8!=keys//8%8)[0];key=keys[remote];rows=key//8;send=key%8
        sp=[];rp=[]
        param=self.refs.get(layer) if a.prediction else None
        if a.prediction:assert param is not None
        for t,s in zip(rows.tolist(),send.tolist()):
            eligible=owners[t]==s
            left,right,b=endpoints(h[t],ident[t,eligible],weight[t,eligible],t,s,layer,param,self.recv.get(layer))
            self.dispatch_B+=b
            if param is not None:sp.append(left);rp.append(right)
        if len(key):
            if sp:
                sp=torch.stack(sp);rp=torch.stack(rp);self.max_mismatch=max(self.max_mismatch,(sp-rp).abs().max().item())
            else:sp=rp=0
            banks=2 if a.method=='echo' else int(a.method in ('rect','single'))
            if not self.stores:self.stores=[Store('q8',n,8,d) for _ in range(banks)]
            old=[s.get(key) for s in self.stores]
            previous=(.35*old[0]+.65*old[1] if len(old)==2 else old[0] if old else 0)
            to_send=y[remote]-sp+a.gain*previous
            wire=encode4(to_send,a,rows,send,layer);restored=decode4(wire,a,d,layer);self.return_B+=wire.nbytes
            for j,state in enumerate(self.stores):
                beta=(.7,.3)[j] if banks==2 else a.beta
                state.put(key,beta*old[j]+(1-beta)*(to_send-restored))
            y[remote]=restored+rp
        return torch.zeros(n,d).index_add_(0,keys//8,y).bfloat16().to(x.device)
def forward(model,ids,run=None):
    with ExitStack() as stack:
        if run:
            for i,l in enumerate(model.model.layers):
                if not hasattr(l.mlp,'moe_infer'):continue
                def implement(block,x,ids,g,layer=i):return run.apply(block,x,ids,g,layer)
                stack.enter_context(patch.object(l.mlp,'moe_infer',MethodType(implement,l.mlp)))
        return model(ids,use_cache=False).logits.detach().float().cpu()
def calibrate(records,rank,layer,nexp):
    hs,ids,g,ys=map(torch.cat,zip(*records));h=hs.float();n,d=h.shape
    torch.manual_seed(61220+layer)
    def basis(x):
        return torch.pca_lowrank(x,q=min(rank+6,*x.shape),niter=2)[2][:,:rank].bfloat16().float()
    rows=torch.arange(n);chosen=rows%ids.shape[1]
    V=basis(h);U=basis(ys[rows,chosen].float())
    C=torch.zeros(nexp,rank,rank);bias=torch.zeros(nexp,d)
    for e in range(nexp):
        i,j=torch.where(ids==e)
        if not len(i):continue
        a=g[i,j].square();a/=a.sum();x=h[i];y=ys[i,j].float()
        mx=a@x;my=a@y;z=(x-mx)@V;target=(y-my)@U;zz=z.T@(a[:,None]*z)
        c=torch.linalg.solve(zz+(.125*zz.diag().mean()+1e-7)*torch.eye(rank),z.T@(a[:,None]*target))
        C[e]=c.bfloat16().float();bias[e]=my-(mx@V@C[e])@U.T
    return {k:v.bfloat16().contiguous() for k,v in dict(V=V,U=U.T,C=C,b=bias).items()}
def modes(extra):
    return list(dict.fromkeys(['grouped_bf16','rotated2','predictive2','ordinary3','dual3','temporal3','p3ordinary3','p3temporal3','stateless3','predictive3',*extra]))
@torch.inference_mode()
def launch(a):
    torch.set_num_threads(1);full=a.mode!='probe';validate(a.checkpoint,full)
    cfg=AutoConfig.from_pretrained(a.checkpoint,trust_remote_code=True,local_files_only=True)
    cfg._attn_implementation='eager';assert (cfg.hidden_size,cfg.num_hidden_layers,cfg.n_routed_experts,cfg.num_experts_per_tok,cfg.n_shared_experts)==(2048,27,64,6,2)
    if not full:
        cfg.hidden_size=256;cfg.num_hidden_layers=3;cfg.intermediate_size=64;cfg.moe_intermediate_size=32
        cfg.num_attention_heads=2;cfg.num_key_value_heads=2;cfg.kv_lora_rank=32
        cfg.qk_nope_head_dim=16;cfg.qk_rope_head_dim=16;cfg.v_head_dim=16;cfg.vocab_size=320
        torch.manual_seed(61218);klass=get_class_from_dynamic_module('modeling_deepseek.DeepseekV2ForCausalLM',str(a.checkpoint),local_files_only=True)
        net=klass(cfg).bfloat16();fit=[torch.randint(0,320,(1,16)) for _ in range(3)];docs=[('synthetic',torch.randint(0,320,(1,11)))]
    else:
        assert a.fit and a.documents
        assert sha(a.fit)==sha(ROOT/'phase4/results/fit.json'), 'Use sealed independent fit articles'
        fitdata=json.loads(a.fit.read_text())['items'];scored=json.loads(a.documents.read_text())['items']
        assert not {q['cluster'] for q in fitdata}&{q['cluster'] for q in scored}
        tok=AutoTokenizer.from_pretrained(a.checkpoint,trust_remote_code=False,local_files_only=True)
        def tokenize(doc):return tok(doc['text'],add_special_tokens=False,return_tensors='pt').input_ids
        fit=[tokenize(q) for q in fitdata];docs=[(q['id'],tokenize(q)) for q in scored]
        net=AutoModelForCausalLM.from_pretrained(a.checkpoint,config=cfg,torch_dtype=torch.bfloat16,trust_remote_code=True,local_files_only=True)
    net=net.eval().to(a.device);out=a.output;out.mkdir(parents=True,exist_ok=True)
    conditions=dict(implementation=sha(__file__),revision=META['revision'],checkpoint_manifest=sha(HERE/'manifest.json'),
                    fit=sha(a.fit) if full else 'synthetic',predictor_rank=32 if full else 8)
    if a.mode in ('probe','fit'):
        records={}
        for data in fit:
            x=data.to(a.device);base=forward(net,x);check=forward(net,x,Pass('instrumented',captures=records))
            assert torch.equal(base,check),'Native uncompressed logits differ'
        paths={}
        for l,r in records.items():
            weights=calibrate(r,conditions['predictor_rank'],l,cfg.n_routed_experts);path=out/f'weights{l:02}.safetensors';save_file(weights,str(path));paths[path.name]=sha(path)
        save(out/'fit.json',dict(conditions=conditions,weights=paths))
        if a.mode=='fit':return
    manifest=json.loads((out/'fit.json').read_text());assert manifest['conditions']==conditions
    weights={}
    for n,digest in manifest['weights'].items():
        assert sha(out/n)==digest;weights[int(n[7:9])]=load_file(str(out/n))
    if not full:selected=modes(['p3stateless3','fit4','fitpredict4'])
    else:
        fr=json.loads(a.freeze.read_text());selected=modes([fr['models'][m][role] for m in ('olmoe','granite') for role in ('primary','ordinary')])
    identity=dict(fit_manifest=sha(out/'fit.json'),score_manifest=sha(a.documents) if full else 'synthetic',
                  freeze=sha(a.freeze) if full else None,conditions=conditions)
    rows=[];parity=[]
    for j,(id,doc) in enumerate(docs):
        store=out/'articles'/f'{j:04}.json'
        if store.exists():
            completed=json.loads(store.read_text())
            assert completed['identity']==identity and completed['control']['id']==id
            assert [r['method'] for r in completed['rows']]==['native',*selected]
            rows.extend(completed['rows']);parity.append(completed['control']);continue
        first=len(rows)
        x=doc.to(a.device);reference=[]
        with ExitStack() as hooks:
            for layer in net.model.layers:
                if hasattr(layer.mlp,'moe_infer'):
                    hooks.callback(layer.mlp.gate.register_forward_hook(lambda mod,args,out:reference.append(out[0].cpu())).remove)
            base=forward(net,x)
        native=Pass('instrumented')
        assert torch.equal(base,forward(net,x,native)) and len(reference)==len(native.routes)
        assert all(torch.equal(l,r) for l,r in zip(reference,native.routes))
        parity.append(dict(id=id,exact_native_logits=True,exact_routing=True,topk=reference[0].shape[1],routed_layers=len(reference),dense_layers=len(net.model.layers)-len(reference)))
        for method in ['native',*selected]:
            run=Pass(method,weights if method!='native' and ARMS[method].prediction else {})
            y=base if method=='native' else forward(net,x,run)
            logits=y[0,:-1];targets=doc[0,1:];ref=base[0,:-1]
            diff=sum(int((l.sort(1).values!=r.sort(1).values).any(1).sum()) for l,r in zip(run.routes,native.routes))
            rows.append(dict(id=id,method=method,n=len(targets),nll_sum=float(torch.nn.functional.cross_entropy(logits.double(),targets,reduction='sum')),
                correct=int((logits.argmax(1)==targets).sum()),logit_sse=float((logits-ref).double().square().sum()),logit_elements=logits.numel(),
                changed_routes=diff,routes=len(native.routes)*doc.numel(),return_B=run.return_B,dispatch_B=run.dispatch_B,
                ledger_B=sum(store.nbytes for store in run.stores),max_endpoint_error=run.max_mismatch))
            assert run.max_mismatch==0
        save(store,dict(identity=identity,control=parity[-1],rows=rows[first:]))
    save(out/'scores.json',dict(scope='pretrained BF16 on one device, virtual senders' if full else 'random publisher architecture operator probe only',
                               rows=rows,native_controls=parity,**identity))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['probe','fit','score']);p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path);p.add_argument('--fit',type=Path);p.add_argument('--documents',type=Path);p.add_argument('--freeze',type=Path)
    p.add_argument('--device',default='cpu');launch(p.parse_args())
