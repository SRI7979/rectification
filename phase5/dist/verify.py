"""A third process checks rank outputs against immutable Phase 4, without exposing gold to either endpoint."""
from pathlib import Path
import argparse
import torch
from safetensors.torch import load_file
from shared import ROOT, ARMS, u16, u32, file_sha, read, save_json, parts4
from dist_runner import software
from wire4 import decode4

def canonical(w):
    return w[(u32(w,0)*65536+u16(w,4)).argsort(),:].contiguous()

def check(fixture,output):
    manifest=fixture/"manifest.json"; m=read(manifest)
    world,H,T=m["world"],m["width"],m["tokens"]
    ranks=[read(output/f"rank{i}.json") for i in range(world)]
    backend=ranks[0]["info"]["backend"]
    sources=software(backend); fixture_sha=file_sha(manifest); cases=ranks[0]["cases"]
    for p,h in m["oracle_source_sha256"].items():
        if file_sha(ROOT/p)!=h:raise ValueError(f"Changed oracle {p}")
    for i,r in enumerate(ranks):
        assert r["rank"]==i and r["checked"] and r["source_sha256"]==sources and r["fixture_sha256"]==fixture_sha
        assert r["cases"]==cases and r["info"]["backend"]==backend
    def rank_outputs(rep,case,l):
        y=torch.empty(T,H,dtype=torch.bfloat16); wires=[]
        for i in range(world):
            f=load_file(str(output/f"rank{i}/r{rep}/{case}/{l:02d}.safetensors"))
            y[i::world]=f["combined"];wires.append(f["wire"])
        return y,canonical(torch.cat(wires))
    metrics={}
    for case in cases:
        base="grouped_bf16" if case.startswith("fp32_") else "shared32_plain" if case=="zero_gain" else case
        arm=ARMS[base];py=ph=0; uncommon_codes=uncommon_meta=body=out_diff=0
        rel2=diff2=ref2=0.;peak_output_diff=0.;passed=True
        for l in range(m["layers"]):
            rel=f"oracle/{base}/{l:02d}.safetensors";assert file_sha(fixture/rel)==m["files"][rel]
            gold=load_file(str(fixture/rel))
            gy,gw=gold["combined"],canonical(gold["wire"])
            for rep in range(2):
                y,w=rank_outputs(rep,case,l)
                assert torch.isfinite(y).all()
                if rep==0: first_y,first_w=y,w
                if rep and not(torch.equal(first_y,y) and torch.equal(first_w,w)): passed=False
                assert len(w)==len(gw) and torch.equal(w[:,:9],gw[:,:9])
                assert (u16(w,12)==H).all() and (u16(w,14)==u16(gw,14)).all()
                dy=y.float()-gy.float();out_diff+=(dy!=0).sum().item()
                maxerr=float(dy.abs().max());peak_output_diff=max(peak_output_diff,maxerr)
                # Flag any difference larger than one local BF16 spacing plus FP32 roundoff.
                tol=torch.maximum(gy.abs().bfloat16().nextafter(torch.full_like(gy,float("inf"))).float()-gy.abs().float(),
                                  torch.tensor(3e-7)) + 3e-6*gy.float().abs().amax(1,keepdim=True)
                passed &= bool((dy.abs()<=tol).all())
                if case=="grouped_bf16" or case=="fp32_residual":passed &= torch.equal(y,gy)
                py+=y.numel();ph+=len(w)
                if case.startswith("fp32_"):
                    assert w.shape[1]==16+4*H and (w[:,9]==32).all() and (w[:,10:12]==0).all()
                else:
                    assert w.shape==gw.shape and torch.equal(w[:,:16],gw[:,:16])
                    code,meta,_=parts4(arm,H)
                    uncommon_codes+=int((w[:,16:16+code]!=gw[:,16:16+code]).sum())
                    uncommon_meta+=int((w[:,16+code:]!=gw[:,16+code:]).sum())
                    body+=w[:,16:].numel()
                    if len(w):
                        z=decode4(w.numpy(),arm,H,l);gold_z=decode4(gw.numpy(),arm,H,l)
                        diff2+=float((z.double()-gold_z.double()).square().sum());ref2+=float(gold_z.double().square().sum())
                    if case=="zero_gain" and "shared32_plain" in cases:
                        y0,w0=rank_outputs(rep,"shared32_plain",l)
                        passed &= torch.equal(y0,y) and torch.equal(w0,w)
        if not case.startswith("fp32_"):
            rel2=(diff2/max(ref2,1e-30))**.5
            passed &= rel2<=1e-3
        if case=="grouped_bf16":passed &= (uncommon_meta+uncommon_codes)==0
        s=[r["rank_status"][case] for r in ranks]; records=[l for x in s for l in x["layer_records"]]
        counts=[sum(l["remote_sends"] for l in x["layer_records"]) for x in s]
        assert sum(counts)==sum(l["remote_receives"] for l in records)==ph//2
        dispatch=sum(l["outbound_dispatch_bytes"] for l in records);logical=sum(l["outbound_logical_dispatch_bytes"] for l in records)
        metrics[case]=dict(passed=bool(passed),tested_packets=ph,oracle_code_or_bf16_bytes_different=uncommon_codes,
            oracle_parameter_bytes_different=uncommon_meta,oracle_body_bytes_tested=body,decoded_signal_relative_rmse=rel2,
            compared_output_elements=py,oracle_bf16_elements_different=out_diff,max_abs_combined_error=peak_output_diff,
            sender_home_prediction_max_abs=max(l.get("endpoint_max_abs",0.) for l in records),
            per_forward_aggregate=dict(remote_messages=ph//2,remote_per_sender_rank=counts,
                 return_bytes=sum(l["outbound_return_bytes"] for l in records),logical_dispatch_bytes=logical,
                 fixed_row_dispatch_bytes=dispatch,dispatch_padding_bytes=dispatch-logical,
                 count_exchange_bytes=sum(l["count_exchange_user_bytes"] for l in records),
                 ledger_bytes_per_rank=[x["state_bytes"] for x in s]))
    return dict(passed=all(v["passed"] for v in metrics.values()),cases=cases,fixture_sha256=fixture_sha,
               source_sha256=sources,rank_devices=[r["info"] for r in ranks],model=m["architecture"],T=T,H=H,
               world=world,layers=m["layers"],predictor_loaded_bytes_per_rank=[r["weight_bytes_loaded"] for r in ranks],
               backend=backend,metrics=metrics,scope="Real isolated ranks, fixed development trajectory, two independently reset and reordered passes",
               tolerances=dict(output="1 local BF16 ULP + 3e-6 times per-token peak (absolute floor 3e-7); exact grouped and FP32 raw",
                   decoded_signal_relative_rmse=1e-3,predictor_endpoint="3e-5 times (1+peak abs prediction)",
                   headers="exact, full control/zero-feedback and reordered/reset buffers must match"))
def main():
    a=argparse.ArgumentParser();a.add_argument("--fixture",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True);a.add_argument("--report",type=Path,required=True)
    v=a.parse_args();torch.set_num_threads(1);r=check(v.fixture,v.out)
    save_json(v.report,r);print(r["passed"],v.report)
    if not r["passed"]:raise SystemExit(1)
if __name__=="__main__":main()
