"""Independently serialize and decode with the scored CPU reference implementations."""
from runtime import *

def audit_packet(device,parts):
    got=device.wire.cpu().numpy()
    want=np.concatenate(parts)
    assert got.shape==want.shape
    return {"bytes":len(got),"different_bytes":int(np.count_nonzero(got!=want)),
            "gpu_sha256":hashlib.sha256(got).hexdigest(),"cpu_sha256":hashlib.sha256(want).hexdigest()}

def cpu_dispatch(c,kind,weights):
    fn=packets if kind in packets.FORMATS else packets.legacy
    records=[None]*c.n;pred=torch.zeros(c.n,c.d);xx=torch.zeros(c.n,c.d)
    for k in c.count.unique().tolist():
        ix=torch.where(c.count==k)[0];x=c.h[c.rows[ix]];e=c.ids[ix,:k];g=c.gates[ix,:k]
        w=fn.encode(x,e,g,g[:,:0],c.rows[ix],c.peer[ix],c.layer,kind)
        row,peer,dx,er,gr,_=fn.decode(w,c.layer,c.d,32 if c.model=="granite" else 64)
        assert torch.equal(row,c.rows[ix]) and torch.equal(peer,c.peer[ix])
        xx[ix]=dx.float()
        if weights:pred[ix]=grouped(dx,er,gr,weights,torch.arange(len(ix)),peer)
        for j,loc in enumerate(ix):records[int(loc)]=w[j]
    return records,xx,pred

def cpu_return(c,kind,u):
    if kind in ("fit4","rot3","bf16"):
        arm=legacy_arm(kind)
        wire=encode4(u,arm,c.rows,c.peer,c.layer)
        return wire,decode4(wire,arm,c.d,c.layer).float()
    fn=packets if kind in packets.FORMATS else packets.legacy;empty=c.gates[:,:0]
    w=fn.encode(u.bfloat16(),empty.long(),empty,empty,c.rows,c.peer,c.layer,kind,True)
    return w,fn.decode(w,c.layer,c.d,32 if c.model=="granite" else 64,True)[2].float()

def relative(x,y):
    return float(((x.float()-y.float()).square().sum()/y.float().square().sum().clamp_min(1.e-30)).sqrt())

def audit(p):
    c=p.c;spec=p.spec;p.clear()
    weights=None
    if spec["pred"]:
        weights=load_file(str(p.sender.path));weights["kind"]="mean" if spec["pred"]=="route" else "shared"
    dr,dx,pr=cpu_dispatch(c,spec["dispatch"],weights)
    state=Store("q8",c.t,8,c.d) if spec["feedback"] else None
    rounds=[]
    for cycle in range(1+int(spec["feedback"])):
        output=p.run().cpu()
        u=c.y.float()-pr
        if state:u+=.75*state.get(c.keys)
        rr,q=cpu_return(c,spec["return"],u)
        if state:state.put(c.keys,u-q)
        combined=torch.zeros(c.t,c.d)
        for s in range(8):
            i=c.incoming[:,s];j=i>=0;combined[j]+=q[i[j].long()]+pr[i[j].long()]
            j=i==-2;combined[j]+=c.local[j].float()
        expected=combined.bfloat16().float()
        err=(expected-output.float()).abs()
        mag=expected.abs().bfloat16()
        ulp=mag.nextafter(torch.full_like(mag,float("inf"))).float()-mag.float()
        tol=ulp.clamp_min(3e-7)+3e-6*mag.float().amax(1,keepdim=True)
        # Separate arithmetic at the predictor from the physical packet codec.
        same_u_wire,same_u_q=cpu_return(c,spec["return"],p.innov.cpu())
        d=audit_packet(p.dispatch,dr);r=audit_packet(p.ret,list(rr))
        conditioned=audit_packet(p.ret,list(same_u_wire))
        label={"visit":cycle+1,"dispatch":d,"return":r,"return_same_operand":conditioned,
               "dispatch_decoded_rel_rms":relative(p.dispatch.out.cpu(),dx),
               "return_decoded_rel_rms":relative(p.ret.out.cpu(),q),"same_operand_rel_rms":relative(p.ret.out.cpu(),same_u_q),
               "final_max_abs":float(err.max()),"coordinates_over_tolerance":int((err>tol).sum()),
               "route_fields_equal":torch.equal(p.side_ids.cpu(),c.ids) and torch.equal(p.side_gates.cpu(),c.gates)}
        if weights:
            label.update(endpoint_max_abs=float((p.sp-p.hp).abs().max().item()),cpu_pred_rel_rms=relative(p.sp.cpu(),pr),
                         mirror_wire_equal=torch.equal(p.dispatch.wire,p.mirror.wire))
        if state:
            # Conditioned state checks isolate storage from upstream differences.
            ref=Store("q8",c.t,8,c.d);ref.put(c.keys,p.innov.cpu()-p.ret.out.cpu())
            label["state_storage_exact_on_gpu_operands"]=torch.equal(ref.data,p.history.cpu()) and torch.equal(ref.scales,p.scales.cpu())
        label["qualified"]=(d["different_bytes"]==r["different_bytes"]==conditioned["different_bytes"]==0 and
                            label["coordinates_over_tolerance"]==0 and label["return_decoded_rel_rms"]<=.001 and
                            label["dispatch_decoded_rel_rms"]<=.001 and label["route_fields_equal"] and
                            label.get("endpoint_max_abs",0)==0 and label.get("state_storage_exact_on_gpu_operands",True))
        rounds.append(label)
    p.clear()
    return rounds

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--model",default="granite");p.add_argument("--n",type=int,default=8);p.add_argument("--layer",type=int,default=5)
    a=p.parse_args();torch.set_num_threads(1);lib=shader();c=Capture(a.model,a.layer,a.n)
    from runtime import baselines
    methods=baselines(a.model)|{"rot3":[dict(dispatch="fp8",**{"return":"rot3"},pred=True,feedback=False)]*24}
    for name,spec in methods.items():
        res=audit(Program(c,spec[a.layer],lib))
        print(name,[(j['qualified'],j['dispatch']['different_bytes'],j['return']['different_bytes'],j['return_same_operand']['different_bytes'],j['coordinates_over_tolerance'],j.get('cpu_pred_rel_rms')) for j in res],flush=True)
