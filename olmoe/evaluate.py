"""Run the native reference, identity check, grouped controls and paired precision sweep."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from safetensors import safe_open
import torch
from torch.nn import functional as F
import transformers
from transformers import AutoTokenizer, OlmoeConfig, OlmoeForCausalLM
from transformers.models.olmoe.modeling_olmoe import OlmoeRotaryEmbedding

from communication import ForwardState, instrument
from prepare import DATA_REV, MODEL, REV


def fingerprint_inputs(root):
    expected = {
        "config.json": "21dc57233d4664eccd9734f5d46563a3716ff88dea5be0d33483fc2df9ce1482",
        "model.safetensors.index.json": "0c1713a6cd423db918a95ec64e2145444d86b19b979075f8326129401ed1cb80",
        "tokenizer.json": "ff3f2a2fc3b88f6f8504650e2ebb8e018bc4206a90eb41f1a9ff351e02e44ff9",
        "test.parquet": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    }
    index = json.loads((root/"model.safetensors.index.json").read_text())
    hashes = {}
    for name in sorted(set(expected) | set(index["weight_map"].values())):
        with (root/name).open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
        if name in expected and hashes[name] != expected[name]:
            raise ValueError(f"{name} does not match the pinned research input")
    return hashes


def load_model(root, device):
    config = OlmoeConfig.from_pretrained(root, local_files_only=True)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = OlmoeForCausalLM(config)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    tensors = {}
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(root / shard, framework="pt") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
    if {t.dtype for t in tensors.values()} != {torch.bfloat16}:
        raise ValueError("Run prepare.py to make the BF16 cache")
    model.load_state_dict(tensors, strict=True, assign=True)
    model.model.rotary_emb = OlmoeRotaryEmbedding(config, device=device)
    model.eval().requires_grad_(False)
    if device.type == "mps":
        # Hold only one decoder layer on Metal. Restore the original CPU mmap views.
        for module in [model.model.embed_tokens, model.model.norm, model.lm_head]:
            module.to(device)
        for layer in model.model.layers:
            host = layer.state_dict()

            def stage(module, args):
                module.to(device, non_blocking=True)

            def release(module, args, output, host=host):
                torch.mps.synchronize()
                module.load_state_dict(host, strict=True, assign=True)

            layer.register_forward_pre_hook(stage)
            layer.register_forward_hook(release)
    elif device.type != "cpu":
        model.to(device)
    return model


def windows(root, count, length, seed):
    text = "\n\n".join(pq.read_table(root/"test.parquet", columns=["text"])["text"].to_pylist())
    tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
    tokens = tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
    # One uniformly chosen aligned, nonoverlapping window in each equal-size stratum.
    rng = np.random.default_rng(seed)
    edges = np.linspace(0, len(tokens)//length, count+1, dtype=int)
    if np.any(np.diff(edges) < 1):
        raise ValueError("Not enough full windows")
    starts = [int(rng.integers(a, b))*length for a, b in zip(edges[:-1], edges[1:])]
    ids = torch.tensor([tokens[s:s+length] for s in starts])
    return ids, starts


def metrics(logits, ref, input_ids, routes, ref_routes):
    rows = []
    for i, (pred, target, token) in enumerate(zip(logits, ref, input_ids)):
        pred, target = pred[:-1].float(), target[:-1].float()
        error = pred-target
        route = routes[:, i].sort(dim=-1).values
        original = ref_routes[:, i].sort(dim=-1).values
        retained = (route.unsqueeze(-1) == original.unsqueeze(-2)).any(dim=-1)
        rows.append(dict(nll=F.cross_entropy(pred, token[1:]).item(),
                         next_token_accuracy=(pred.argmax(-1) == token[1:]).float().mean().item(),
                         logit_mse=error.square().mean().item(), max_abs_logit=error.abs().max().item(),
                         prediction_changed=(pred.argmax(-1) != target.argmax(-1)).float().mean().item(),
                         route_set_changed=(route != original).any(-1).float().mean().item(),
                         expert_replaced=1-retained.float().mean().item()))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def evaluate(args):
    if transformers.__version__ != "4.48.1":
        raise RuntimeError("The MoE instrumentation is pinned to transformers==4.48.1")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    root, out, device = args.cache, args.out, torch.device(args.device)
    hashes = fingerprint_inputs(root)
    inputs, starts = windows(root, args.windows, args.length, args.seed)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise ValueError("Use an empty output directory for a new run")
    model = load_model(root, device)
    count, length = inputs.shape
    manifest = dict(model=MODEL, revision=REV, dataset="Salesforce/wikitext/wikitext-2-raw-v1/test",
                    dataset_revision=DATA_REV, input_file_sha256=hashes,
                    window_starts=starts, seed=args.seed, length=length, windows=count,
                    scored_tokens=count*(length-1), threads=args.threads, device=str(device), platform=platform.platform(),
                    python=sys.version, torch=torch.__version__, transformers=transformers.__version__,
                    numpy=np.__version__, source_sha256={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                                        for name in ("evaluate.py","communication.py","prepare.py")})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))
    np.save(out/"input_ids.npy", inputs.numpy())
    device_inputs = inputs.to(device)
    rows, per_window, checks = [], [], []
    trace_dir = out/"traces"
    trace_dir.mkdir()
    native_logits = native_routes = grouped_logits = grouped_routes = None
    grid = [("native", 0, 0), ("off", 0, 0)]
    for ranks in (8, 16, 32):
        grid.append(("grouped", ranks, 0))
        for bits in (8, 4, 3, 2):
            grid.extend((mode, ranks, bits) for mode in ("plain", "ledger"))
    for mode, ranks, bits in grid:
        state = ForwardState(mode, ranks, bits)
        with instrument(model, state):
            start = perf_counter()
            logits = model(input_ids=device_inputs, use_cache=False).logits.cpu()
            elapsed = perf_counter()-start
        if not torch.isfinite(logits).all():
            raise ValueError(f"Nonfinite logits in {mode}, {ranks}, {bits}")
        shape = (model.config.num_hidden_layers, count, length, -1)
        routes = torch.stack(state.ids).reshape(shape)
        gates = torch.stack(state.gates).reshape(shape)
        np.savez_compressed(trace_dir/f"{mode}-{ranks}-{bits}.npz", experts=routes.numpy(), weights=gates.numpy())
        if mode == "native":
            native_logits, native_routes = logits, routes
        if mode == "off":
            # Same expert contributions, precision and reduction order as upstream.
            torch.testing.assert_close(logits, native_logits, rtol=0, atol=0)
            torch.testing.assert_close(routes, native_routes, rtol=0, atol=0)
        if mode == "grouped":
            checks.extend(dict(ranks=ranks, layer=i, **check) for i, check in enumerate(state.group_checks))
            write_csv(out/"grouped_parity.csv", checks)
        if mode == "plain":
            plain_initial_routes = routes[:2]
        if mode == "ledger":
            # At layer 0 every residual is zero, hence layer 1 also receives
            # the very same input for the paired plain and ledger runs.
            torch.testing.assert_close(routes[:2], plain_initial_routes, rtol=0, atol=0)
        if mode in ("native", "off", "grouped"):
            grouped_logits, grouped_routes = logits, routes
        elif not torch.equal(routes[0], native_routes[0]):
            raise AssertionError("Layer-0 routes changed before any communication")
        obs = metrics(logits, native_logits, inputs, routes, native_routes)
        ctrl = metrics(logits, grouped_logits, inputs, routes, grouped_routes)
        info = dict(mode=mode, ranks=ranks, bits=bits)
        for i, (o,c) in enumerate(zip(obs,ctrl)):
            per_window.append(dict(**info, window=i, **o, grouped_logit_mse=c["logit_mse"],
                                   grouped_route_set_changed=c["route_set_changed"]))
        avg = {k:float(np.mean([x[k] for x in obs])) for k in obs[0]}
        hidden = model.config.hidden_size
        bfbytes = state.messages*hidden*2
        packed = state.messages*(hidden*bits//8 + hidden//32*4) if bits else bfbytes
        row = dict(**info, scored_tokens=count*(length-1), perplexity=math.exp(avg["nll"]),
                   mean_nll=avg["nll"], next_token_accuracy=avg["next_token_accuracy"],
                   logit_rmse=math.sqrt(avg["logit_mse"]), max_abs_logit=max(x["max_abs_logit"] for x in obs),
                   prediction_changed=avg["prediction_changed"], route_set_changed=avg["route_set_changed"],
                   expert_replaced=avg["expert_replaced"],
                   grouped_logit_rmse=math.sqrt(np.mean([x["logit_mse"] for x in ctrl])),
                   grouped_route_set_changed=np.mean([x["route_set_changed"] for x in ctrl]),
                   remote_groups=state.messages, local_groups=state.local_messages, revisits=state.revisits,
                   bf16_return_bytes_same_routes=bfbytes, theoretical_return_bytes=packed,
                   return_savings_fraction=(1-packed/bfbytes) if bfbytes else "",
                   ledger_bytes=state.ledger.nbytes if state.ledger is not None else 0,
                   ledger_read_write_bytes=state.messages*hidden*8 if state.ledger is not None else 0,
                   ledger_host_seconds=state.ledger_seconds, forward_seconds=elapsed)
        rows.append(row)
        write_csv(out/"metrics.csv", rows)
        write_csv(out/"windows.csv", per_window)
        print(f"{mode:7} {ranks:2} {bits}  PPL {row['perplexity']:.4f}  logit RMSE {row['logit_rmse']:.4f}  "
              f"changed sets {avg['route_set_changed']:.2%}  {elapsed:.1f}s", flush=True)
    # Repeat the last, most strongly perturbed configuration with freshly allocated
    # state. Catch any residuals accidentally retained by the model between calls.
    del state
    repeat = ForwardState(mode, ranks, bits)
    with instrument(model, repeat):
        repeated_logits = model(input_ids=device_inputs, use_cache=False).logits.cpu()
    torch.testing.assert_close(repeated_logits, logits, rtol=0, atol=0)
    torch.testing.assert_close(torch.stack(repeat.ids).reshape(shape), routes, rtol=0, atol=0)
    torch.testing.assert_close(torch.stack(repeat.gates).reshape(shape), gates, rtol=0, atol=0)
    proof = dict(native_off_logits_bitwise_equal=True, native_off_routes_equal=True,
                 same_input_grouped_layer_checks=len(checks),
                 fresh_ledger_repeat=dict(**info, logits_bitwise_equal=True, routes_equal=True, gates_equal=True))
    (out/"verification.json").write_text(json.dumps(proof, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--windows", type=int, default=16)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--seed", type=int, default=1729)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.windows < 1 or not 2 <= args.length <= 4096:
        p.error("windows must be positive and length must be in 2..4096")
    evaluate(args)
