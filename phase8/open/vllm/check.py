"""Read-only source contract checks and a loopback synthetic HTTP test of the scoring CLI."""
import argparse
import ast
import copy
import hashlib
from http.server import BaseHTTPRequestHandler,HTTPServer
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import urllib.request
from score import metric
from serve import command,REV

HERE=Path(__file__).resolve().parent
VLLM="ee0da84ab9e04ac7610e28580af62c365e898389" # v0.24.0 tagged commit
MO=f"https://raw.githubusercontent.com/NVIDIA/Model-Optimizer/{REV}/"
VL=f"https://raw.githubusercontent.com/vllm-project/vllm/{VLLM}/"
URLS=dict(modelopt_plugin=MO+"modelopt/torch/quantization/plugins/vllm.py",modelopt_readme=MO+"examples/vllm_serve/README.md",
          modelopt_launcher=MO+"examples/vllm_serve/vllm_serve_fakequant.py",vllm_protocol=VL+"vllm/entrypoints/openai/completion/protocol.py",
          vllm_serving=VL+"vllm/entrypoints/openai/completion/serving.py",vllm_logprobs=VL+"vllm/logprobs.py")

def source_check(root):
    raw={}
    for name,url in URLS.items():
        if root:raw[name]=(root/name).read_bytes()
        else:raw[name]=subprocess.check_output(["curl","-fsSL","--retry","2",url])
    src={k:v.decode() for k,v in raw.items()}
    body=ast.parse(src["modelopt_plugin"])
    wrappers={n.name:n for n in ast.walk(body) if isinstance(n,ast.ClassDef) and n.name=="_QuantVLLMRoutedExperts"}
    methods={n.name:ast.unparse(n) for n in wrappers["_QuantVLLMRoutedExperts"].body if isinstance(n,ast.FunctionDef)}
    assert all("self.dispatch_quantizer(x)" in methods[n] and "self._combine_hooked()" in methods[n] for n in ("forward_modular","forward_monolithic"))
    assert "self.combine_quantizer(fused_output)" in methods["_quantize_combine"] and "copy_(" in methods["_quantize_combine"]
    assert all(term in methods["_hook_combine"] for term in ("finalize_async","finalize","fused_expert_output"))
    assert "BatchedExperts" in methods["_check_combine_scale"]
    assert all(v in src["modelopt_readme"] for v in ("moe_dispatch_nvfp4","moe_combine_nvfp4","allgather_reducescatter","unweighted per-expert rows"))
    assert 'default=os.environ.get("RECIPE_PATH")' in src["modelopt_launcher"]
    assert all(k in (HERE/"joint_nvfp4.yaml").read_text() for k in ("algorithm: max","$import: moe_dispatch_nvfp4","$import: moe_combine_nvfp4","$import: base_disable_all"))
    assert all(k in src["vllm_protocol"] for k in ("prompt_logprobs: list[dict[int, Logprob] | None]","prompt_token_ids: list[int] | None","return_token_ids: bool"))
    assert "prompt_logprobs=final_res.prompt_logprobs" in src["vllm_serving"] and "prompt_token_ids if request.return_token_ids else None" in src["vllm_serving"]
    assert "rank: int | None" in src["vllm_logprobs"]
    return {k:dict(url=URLS[k],sha256=hashlib.sha256(v).hexdigest()) for k,v in raw.items()}

def response(ids,nll,rank):
    pos=[None]+[{str(t):dict(logprob=-v,rank=r)} for t,v,r in zip(ids[1:],nll,rank)]
    return {"choices":[{"index":0,"token_ids":[9999],"prompt_token_ids":ids,"prompt_logprobs":pos,"finish_reason":"length"}]}

def loopback():
    input_rows=[dict(id="a",ids=[31,52,7],granite_ids=[1,2]),dict(id="b",ids=[3,19],granite_ids=[8,6,1,2])]
    truth={(31,52,7):([2.,.25],[4,1]),(3,19):([.75],[1]),(1,2):([.25],[1]),(8,6,1,2):([1.,.5,2.],[3,1,10])}
    received=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path=="/v1/completions"
            req=json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ids=req.pop("prompt");received.append(ids)
            assert req==dict(model="rectification-eval",prompt_logprobs=1,return_token_ids=True,max_tokens=1,temperature=0,add_special_tokens=False,stream=False)
            result=response(ids,*truth[tuple(ids)])
            data=json.dumps(result).encode();self.send_response(200);self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data)
        def log_message(self,*args):pass
    srv=HTTPServer(("127.0.0.1",0),Handler);thread=threading.Thread(target=srv.serve_forever,daemon=True);thread.start()
    result={}
    try:
        with tempfile.TemporaryDirectory() as name:
            d=Path(name);panel=d/"docs.json";panel.write_text(json.dumps(dict(items=input_rows)))
            for key,expected in [("ids",(3,3.,2)),("granite_ids",(4,3.75,2))]:
                target=d/(key+".json");args=[sys.executable,"-B",str(HERE/"score.py"),"--docs",str(panel),"--key",key,"--output",str(target),"--port",str(srv.server_port)]
                subprocess.run(args,check=True)
                got=json.loads(target.read_text())
                n,s,correct=expected
                assert got["targets"]==n and sum(row["correct"] for row in got["rows"])==correct and got["nll"]==s/n
                assert got["accuracy"]==correct/n and got["ppl"]==math.exp(s/n)
                result[key]=dict(synthetic_targets=n,loss_sum=s,correct=correct)
            assert received==[r[k] for k in ["ids","granite_ids"] for r in input_rows]
    finally:srv.shutdown();thread.join();srv.server_close()
    obj=response([4,5],[1.],[2])
    for change in (lambda x:x["choices"][0].update(prompt_token_ids=[9,5]),
                   lambda x:x["choices"][0]["prompt_logprobs"][1]["5"].update(rank=None),
                   lambda x:x["choices"][0]["prompt_logprobs"][1]["5"].update(logprob=1.)):
        bad=copy.deepcopy(obj);change(bad)
        try:metric([4,5],bad)
        except ValueError:continue
        raise AssertionError("Invalid completion accepted")
    cmd=command(Path("/tmp/Model-Optimizer"),Path("/tmp/model"),8001,8)
    assert cmd[1].endswith("examples/vllm_serve/vllm_serve_fakequant.py") and cmd[-4:]==["--host","127.0.0.1","--port","8001"]
    return result

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--cached-upstream",type=Path);ap.add_argument("--verify-online",action="store_true")
    ap.add_argument("--write-receipt",type=Path);args=ap.parse_args()
    report=dict(mock_http=loopback(),physical_gpu_runs=0,scope="Source contract + loopback simulation")
    if args.cached_upstream or args.verify_online:report["verified_sources"]=source_check(args.cached_upstream)
    if args.write_receipt:
        with args.write_receipt.open("x") as f:json.dump(report,f,indent=2);f.write("\n")
    print(json.dumps(report,indent=2))
