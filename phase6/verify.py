"""Check source bindings, numerical controls, eligibility decisions and matched experimental units."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
from baseline import verify as historical

P=Path(__file__).resolve().parent
ROOT=P.parent
def read(path):
    return json.loads((P/path).read_text())
def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def check_hashes(table,local=ROOT):
    for name,expected in table.items():
        path=ROOT/name if "/" in name else local/name
        if name=="prior_resident":path=ROOT/"phase5/metal/resident_granite.py"
        assert sha(path)==expected,name


def joint_live_audit(path):
    command=[sys.executable,"-B",str(P/"nvidia/live_joint_verify.py"),
             "--joint-gate",str(P/"nvidia/fp8_joint_gloo.json"),str(path)]
    return json.loads(subprocess.check_output(command,text=True))[0]


def live_checks(model, checkpoint):
    p=P/"nvidia"/f"{model}_live"
    gate=json.loads((p/"eligible.json").read_text())
    assert gate["world"]==2 and "grouped_bf16" in gate["cases"]
    stats={}
    counts={}
    for rank in range(2):
        report=json.loads((p/f"rank{rank}.json").read_text())
        shadow=p/f"shadow{rank}.json"
        s=json.loads(shadow.read_text())
        cfg=report["settings"]
        assert report["passed"] and cfg["model"]==model and cfg["backend"]=="gloo" and cfg["world"]==2
        assert cfg["documents_sha256"]==sha(P/"nvidia/workloads.json")
        assert cfg["checkpoint_index_sha256"]==checkpoint["model.safetensors.index.json"]["sha256"]
        assert cfg["checkpoint_config_sha256"]==checkpoint["config.json"]["sha256"]
        assert gate["shadow_sha256"][rank]==sha(shadow) and s["source"]==sha(P/"nvidia/live_shadow.py")
        check_hashes(s["sources"])
        assert s["rank_report_sha256"]==sha(p/f"rank{rank}.json")
        for key,m in s["metrics"].items():
            assert key in report["quality"] and m["records"]>0 and m["forwards"]==cfg["generate"]
            ratio=math.sqrt(m["error_sse"]/max(m["reference_sse"],1e-30))
            assert math.isclose(ratio,m["decoded_relative_rmse"])
            assert len(m["layer_checks"])==cfg["generate"]*(24 if model=="granite" else 16)
            assert len(m["pass_by_forward"])==cfg["generate"]
            segment_pass=True
            for row in m["layer_checks"]+m["pass_by_forward"]:
                local_ratio=math.sqrt(row["error_sse"]/max(row["reference_sse"],1e-30))
                assert math.isclose(local_ratio,row["decoded_relative_rmse"])
                segment_pass &= local_ratio<=1e-3
            assert m["passed"]==bool(m["output_elements"] and m["bad_header"]==m["bad_output"]==m["bad_same_packet_output"]==0
                and segment_pass and (key!="grouped_bf16" or m["changed_bytes"]==0))
            stats.setdefault(key,[]).append(m["passed"])
            counts.setdefault(key,[]).append([m["bytes"],m["reference_received_bytes"],m["records"],m["reference_received_records"]])
    for v in counts.values():
        sent,recv,ns,nr=np.sum(v,axis=0)
        assert sent==recv and ns==nr
    assert set(gate["cases"])=={k for k,v in stats.items() if len(v)==2 and all(v)}
    assert set(gate["rejected"])==set(stats)-set(gate["cases"])
    result=read(f"nvidia/live_joint_{model}_gloo.json")
    joint=joint_live_audit(P/"nvidia"/f"live_joint_{model}_gloo.json")
    assert result["passed"] and result["model"]==model and "pretrained" in result["scope"]
    assert result["world"]==2 and result["backend"]=="gloo" and len(result["ranks"])==2
    assert result["checkpoint_index_sha256"]==checkpoint["model.safetensors.index.json"]["sha256"]
    assert result["joint_gate_sha256"]==sha(P/"nvidia/fp8_joint_gloo.json")
    assert result["workload_sha256"]==sha(P/"nvidia/workloads.json")
    check_hashes(result["source_sha256"])
    return dict(shadow_eligible=gate["cases"],shadow_rejected=gate["rejected"],two_rank_joint=joint)


def engineering():
    hist=historical()
    assert hist==read("results/baseline.json")
    hw=read("results/hardware.json")
    assert hw["mps"] and hw["cuda_devices"]==0 and hw["nccl"] is False
    fold=read("folding/cpu.json")
    assert fold["source_sha256"]==sha(P/"folding/test_fold.py")
    assert fold["source_raw_vs_stored"]["rel_rms"]==fold["native_bf16_outputs_vs_appended"]["rel_rms"]==0
    assert fold["different_packet_rows"]==fold["unique_remote_messages"]==928 and fold["wire_bytes"]==928*784
    assert fold["downfold_real_arithmetic_FP64_max_relative_RMS"]<1e-12 and fold["differing_bytes"]==90334
    m=read("deepseek/manifest.json");probe=read("deepseek/probe.json")
    assert sum(s["size"] for s in m["shards"].values())>=m["tensor_bytes"]>hw["memory_bytes"]
    assert probe["scope"].startswith("random") and probe["conditions"]["implementation"]==sha(P/"deepseek/experiment.py")
    assert all(x["exact_native_logits"] and x["exact_routing"] for x in probe["native_controls"])
    assert all(x["max_endpoint_error"]==0 for x in probe["rows"])
    gate=read("nvidia/host_gate.json");check_hashes(gate["source"])
    assert gate["passed"] and gate["backend"]=="cpu" and len(gate["rows"])==20
    assert all(r["exact_reset"] and r["exact_shuffled_combine"] and r["exact_metadata"] for r in gate["rows"])
    ir=read("nvidia/offline.json");check_hashes(ir["source"])
    assert {x["sm"] for x in ir["modules"]}=={"sm_80","sm_90"} and len(ir["modules"])==24
    assert all(set(x["entries"])=={"encode_returns","decode_returns","combine_returns"} for x in ir["modules"])
    rank={}
    for suffix in ("2","4","8","granite"):
        f="nvidia/full_gloo"+suffix+".json";r=read(f);q=read("nvidia/eligible_gloo"+suffix+".json");check_hashes(r["source_sha256"])
        assert r["backend"]=="gloo" and len(r["rank_devices"])==r["world"]
        assert sha(P/f)==q["complete_audit_sha256"]
        rejected={k for k,s in r["metrics"].items() if not s["passed"]}
        assert rejected==set(q["rejected"]) and set(q["cases"])==set(r["cases"])-rejected
        assert {"grouped_bf16","rotated2","shared32_single_owner","shared32_p3_stateless","shared32_fit4_single"}<=set(q["cases"])
        for k,s in r["metrics"].items():
            counts=s["per_forward_aggregate"];assert sum(counts["remote_per_sender_rank"])*2==s["tested_packets"]
            assert s["passed"] or k in rejected
            assert counts["logical_dispatch_bytes"]+counts["dispatch_padding_bytes"]==counts["fixed_row_dispatch_bytes"]
        rank[suffix]=dict(world=r["world"],packets=sum(s["tested_packets"] for s in r["metrics"].values()),eligible=len(q["cases"]),rejected=sorted(rejected))
    for f in ["overlap_gloo.json","overlap_gloo4.json"]:
        over=read("nvidia/"+f);assert over["source"]==sha(P/"nvidia/overlap.py")
        assert over["world"] in (2,4) and over["backend"]=="gloo"
        for r in over["rows"]:
            raw=np.asarray(r["raw_max_rank_samples"])
            assert len(raw)==over["repeats"] and np.allclose(np.quantile(raw,.95,axis=0),r["p95"])
    joint=read("nvidia/fp8_joint_gloo.json")
    assert joint["passed"] and joint["backend"]=="gloo" and joint["source_sha256"]==sha(P/"nvidia/fp8_joint.py")
    assert all(k["passed"] for k in joint["gates"]) and len(joint["gates"])==84
    for r in joint["timings"]:
        samples=np.asarray(r["rank_max_samples"])
        assert np.allclose(np.median(samples,axis=0),r["p50"]) and np.allclose(np.percentile(samples,95,axis=0),r["p95"])
    diagnosis=read("nvidia/diagnosis.json")
    for case in diagnosis["cases"]:
        assert case["verification_report_sha256"]==sha(P/f'nvidia/full_gloo{case["world"]}.json')
        assert not case["gate"]["passed"] and case["isolated_bucket_retest"]["passed"]
    compiled=read("nvidia/rate_host.json")
    assert compiled["source"]==sha(P/"nvidia/rate_bench.py") and compiled["backend"]=="cpu"
    check_hashes(compiled["components"])
    ordered=read("nvidia/fit_boundary_holdout.json")["results"]
    assert "shared32_ordered_p3_stateless" not in ordered["olmoe"]["eligible"]
    assert "shared32_ordered_fit4_single" not in ordered["granite"]["eligible"]
    rec={}
    for model in ("granite","olmoe"):
        r=read(f"nvidia/recurrent_host_{model}.json")
        assert r["source"]==sha(P/"nvidia/recurrent_gate.py") and r["rate_source"]==sha(P/"nvidia/rate_bench.py")
        check_hashes(r["codec"])
        assert r["machine"]["backend"]=="cpu" and [x["layers"] for x in r["checks"]]==[[0,1],[0,1],[2,3]]
        keys=set(r["eligible"])|set(r["rejected"])
        assert len(keys)==6 and all(set(x["arms"])==keys for x in r["checks"])
        assert set(r["eligible"])=={k for k in keys if all(v["strict_layer_pass"] for x in r["checks"] for v in x["arms"][k])}
        rec[model]=r["rejected"]
    injected=read("nvidia/live_shadow_test.json")
    check_hashes(injected["sources"])
    assert injected["passed"] and len(injected["ranks"])==2
    for k in injected["cases"]:
        passes=all(r[k]["passed"] for r in injected["ranks"])
        assert passes==(k in ("ordinary","bf16","history","owner"))
    tiny={m:joint_live_audit(P/"nvidia"/f"live_joint_tiny_{m}.json") for m in ("granite","olmoe")}
    ad=read("resident/results/audit.json");check_hashes(ad["source_files"],P/"resident")
    records=read("resident/results/packet_checks.json")["rows"]
    assert ad["passed"] and sum(r["messages"] for r in records)==ad["real_trace_returns"]
    assert all(r["all_sender_packets_history_equal"] for r in records)
    gran=read("resident/results/run.json");check_hashes(gran["sources"],P/"resident")
    with (P/"resident/results/serving.csv").open() as f:
        serving={(r["document"],r["arm"]):r for r in csv.DictReader(f)}
    nrequest=0
    for t in gran["timing"]:
        for k,rows in t["samples"].items():
            nrequest+=len(rows);v=np.array([s["request_ms"] for s in rows]);r=serving[t["document"],k]
            assert math.isclose(float(r["p50_ms"]),np.median(v)) and math.isclose(float(r["p95_ms"]),np.percentile(v,95))
    assert ad["measured_full_model_requests"]==nrequest
    with (P/"resident/results/kernel_summary.csv").open() as f:
        ker=[r for r in csv.DictReader(f) if r["backend"]=="mps" and r["arm"]=="shared32_single/gemm_rank" and int(r["messages"])>=1024]
    assert len(ker)==4 and all(float(r["ratio"])>2 for r in ker)
    return dict(historical_files=hist["historical_files"],hardware=hw["chip"],compiled_modules=len(ir["modules"]),
        host_gate_modes=len(gate["rows"]),gloo=rank,fp8_joint_gates=len(joint["gates"]),fp8_joint_timed_samples=len(joint["timings"])*joint["repeats"],
        rate_host_rejected={v["architecture"]:v["rejected"] for v in compiled["results"]},
        recurrent_host_rejected=rec,live_oracle_injections=2,smoke_joint=tiny,
        m4_requests=nrequest,resident_trace_returns=ad["real_trace_returns"],
        m4_large_batch_ratios={r["model"]+"-"+r["messages"]:float(r["ratio"]) for r in ker},random_deepseek_conditions=len(probe["rows"]))


def finished():
    qa=read("quality/results/quality_audit.json");fa=read("quality/results/freeze.json")
    out={}
    for m in ("olmoe","granite"):
        p=P/"quality/results"/m;spec=fa["models"][m]
        ids=[d["id"] for d in json.loads((p/"confirmation_inputs.json").read_text())["items"]]
        ab=read(f"quality/results/{m}/confirmation_summary.json")
        for k in spec["arms"]:
            rs=[r for file in sorted((p/"confirmation").glob(f"batch*-{k}.json")) for r in json.loads(file.read_text())["rows"]]
            assert [r["id"] for r in rs]==ids and len(ids)==spec["n"]
            total=sum(r["n"] for r in rs);nll=sum(r["nll_sum"] for r in rs)/total
            assert math.isclose(math.exp(nll),ab["absolute"][k]["ppl"]["point"],rel_tol=1e-9)
            assert math.isclose(sum(r["correct"] for r in rs)/total,ab["absolute"][k]["accuracy"]["point"])
            if k!="native":
                for r in rs:
                    c=r["cost"]
                    assert c["remote"]*ab["absolute"][k]["packet_bytes"]==c["encoded_bytes"]==sum(c[j] for j in ("payload","scales","header"))
        test=ab["primary"];assert qa[m]["all_checks_passed"] and test["primary"]==spec["primary"]
        assert test["qualified"]==(max(test["bootstrap_upper"],test["upper"])<math.log(1.02))
        rate={}
        for name,k in spec["rate_secondaries"].items():
            r=ab["rate_family"][name]
            assert r["arm"]==k and r["passed"]==(max(r["upper_t"],r["upper_bootstrap"])<fa["margin"])
            rate[name]=r["passed"]
        out[m]=dict(documents=len(ids),targets=qa[m]["targets_per_arm"],primary=spec["primary"],passes_margin=test["qualified"],rate_passes=rate)
    side=read("sideinfo/results/verification.json");assert side["passed"]
    joint=read("results/matched.json");assert joint["documents"]==48 and joint["targets"]==48*63
    assert joint["frozen_rate"]==sha(P/"quality/results/freeze.json") and joint["frozen_dispatch"]==sha(P/"sideinfo/results/secondary/freeze.json")
    hashes=read("quality/results/checkpoints.json")
    sharded={m:live_checks(m,hashes[m]["verified_files"]) for m in ("olmoe","granite")}
    replicate=joint_live_audit(P/"nvidia/live_joint_granite_gloo_awake.json")
    original=read("nvidia/live_joint_granite_gloo.json")
    repeat=read("nvidia/live_joint_granite_gloo_awake.json")
    assert all(original[k]==repeat[k] for k in ("source_sha256","checkpoint_index_sha256","joint_gate_sha256","timed_orders","workload_sha256"))
    assert all(a["quality"]==b["quality"] for a,b in zip(original["ranks"],repeat["ranks"]))
    windows=read("nvidia/live_joint_granite_power.json")["windows"]
    assert [x["report"] for x in windows]==["live_joint_granite_gloo.json","live_joint_granite_gloo_awake.json"]
    assert all(x["sha256"]==sha(P/"nvidia"/x["report"]) for x in windows)
    assert windows[0]["transitions"] and not windows[1]["transitions"] and windows[1]["assertion"]
    return dict(high_rate=out,sideinfo_fresh_records=side["fresh_records"],shared_subset=joint["targets"],pretrained_gloo=sharded,awake_granite_gloo=replicate)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--engineering",action="store_true");ap.add_argument("--record",action="store_true");a=ap.parse_args()
    data={"engineering":engineering()}
    if not a.engineering:data["complete"]=finished()
    data["passed"]=True
    if a.record:(P/"results"/("engineering_audit.json" if a.engineering else "audit.json")).write_text(json.dumps(data,indent=2)+"\n")
    print(json.dumps(data,indent=2))
