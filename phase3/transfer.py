"""Run a cross-checkpoint development probe with January-selected codecs and gains."""
import argparse
from dataclasses import asdict
import hashlib
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from safetensors import safe_open
from transformers import AutoTokenizer, OlmoeConfig

from common import CACHE as JAN, HERE, OUT, V1, dev_items, locked, read, seed_model, runner
from communication import ForwardState, instrument
from layers import streams
from live import run_batch, State
from stages import choose_roles, native as native_arm, v1cr
from transfer_prepare import CACHE as SEP, DEST, REV, digest


def data(september):
    source = JAN / "validation.parquet"
    if digest(source) != read(V1 / "results/dev_inputs.json")["source_sha256"]:
        raise ValueError("Validation corpus digest differs from saved development manifest")
    text = "\n\n".join(pq.read_table(source, columns=["text"])["text"].to_pylist())
    jan = AutoTokenizer.from_pretrained(JAN, local_files_only=True)
    sep = AutoTokenizer.from_pretrained(september, local_files_only=True)
    a, b = [tok(text, add_special_tokens=False, verbose=False)["input_ids"] for tok in (jan, sep)]
    if a != b or jan.get_vocab() != sep.get_vocab():
        raise ValueError("Token ID map or validation token stream changed")
    items = dev_items(2, 6, 64)
    for item in items:
        start = int(item["id"])
        assert b[start:start + 64] == item["ids"]
    f1, f2 = (OlmoeConfig.from_pretrained(root, local_files_only=True).to_dict()
              for root in (JAN, september))
    ignore = {"_name_or_path", "torch_dtype", "transformers_version"}
    assert {k: v for k, v in f1.items() if k not in ignore} == {k: v for k, v in f2.items() if k not in ignore}
    # Byte equality of serialization is unnecessary for equivalent tokenization.
    evidence = {"data_sha256": digest(source), "validation_tokens": len(b),
                "validation_id_stream_sha256": hashlib.sha256(np.array(b, dtype="<i4").tobytes()).hexdigest(),
                "full_validation_ids_equal": a == b, "full_vocabulary_equal": jan.get_vocab() == sep.get_vocab(),
                "tokens_per_window": 64, "vocab_entries": len(jan.get_vocab()),
                "config_equal_ignoring": sorted(ignore), "weight_samples": {}}
    for name in ("model.layers.0.mlp.gate.weight", "model.layers.0.mlp.experts.0.down_proj.weight",
                 "model.layers.15.self_attn.q_proj.weight"):
        pair = {}
        for which, path in [("January", JAN), ("September", september)]:
            shard = read(path / "model.safetensors.index.json")["weight_map"][name]
            with safe_open(path / shard, framework="pt") as f:
                # Store a sample digest per checkpoint, avoiding a second load of the tensor bank.
                block = f.get_slice(name)[:8, :].contiguous().view(torch.uint8).numpy().tobytes()
            pair[which] = hashlib.sha256(block).hexdigest()
        assert pair["January"] != pair["September"]
        evidence["weight_samples"][name] = dict(first_rows=8, sha256=pair)
    return items, evidence


def selected():
    roles = choose_roles()
    arms = {k: roles[k] for k in ("native", "grouped", "v1_cr")}
    for b in (2, 3):
        arms[f"{b}_cr"] = roles[f"{b}_cr"]
        arms[f"{b}_cr_matched"] = roles[f"{b}_cr"].plain()
        arms[f"{b}_proposed"] = roles[f"{b}_proposed"]
    return arms


@torch.inference_mode()
def check_identity(model, ids):
    seq = torch.tensor([ids[:8]])
    native, off = (ForwardState(mode) for mode in ("native", "off"))
    with instrument(model, native):
        logits = model(seq, use_cache=False).logits
    with instrument(model, off):
        test = model(seq, use_cache=False).logits
    assert torch.equal(logits, test)
    assert torch.equal(torch.stack(native.ids), torch.stack(off.ids))
    assert torch.equal(torch.stack(native.gates), torch.stack(off.gates))
    batch = runner.Batch(model, [{"id": "control", "cluster": "control", "ids": seq[0].tolist()}], DEST)
    cr = State(v1cr, batch.mask)
    with instrument(model, cr):
        cr_logits = model(seq, use_cache=False).logits
    refs = {native_arm: (logits, native.ids), v1cr: (cr_logits, cr.ids)}
    for arm, state, out, _ in streams(model, batch, [native_arm, v1cr], State):
        expected, routes = refs[arm]
        assert torch.equal(out, expected) and torch.equal(torch.stack(routes), torch.stack(state.ids))
    locked(DEST / "identity.json", {"input_ids": seq[0].tolist(), "layers": len(native.ids),
           "interleaved_logits_and_routes_equal_model": [native_arm.key, v1cr.key],
           "bitwise_equal": ["logits", "top8_expert_ids", "top8_gate_weights"],
           "logits_sha256": hashlib.sha256(logits.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()})


def run(cache):
    manifest = read(DEST / "checkpoint.json")
    if manifest["revision"] != REV:
        raise ValueError("Wrong transfer revision")
    items, evidence = data(cache)
    arms = selected()
    files = ["transfer.py", "transfer_prepare.py", "stages.py", "challenge.py", "live.py", "layers.py", "codec.py", "offset.py", "common.py"]
    if any(a.spatial for a in arms.values()):
        files.extend(["spatial.py", "spatial_results/directions.pt"])
    hashes = {f: digest(HERE / f) for f in files}
    hashes["olmoe/evaluate.py"] = digest(HERE.parent / "olmoe/evaluate.py")
    hashes["olmoe/communication.py"] = digest(HERE.parent / "olmoe/communication.py")
    hashes["rectification_v1/runner.py"] = digest(V1 / "runner.py")
    hashes["rectification_v1/method.py"] = digest(V1 / "method.py")
    locked(DEST / "plan.json", {"checkpoint_sha256": digest(DEST / "checkpoint.json"),
           "codebook_sha256": digest(OUT / "calibrated.json"), "src_sha256": hashes, "items": items,
           "roles": {k: asdict(a) for k, a in arms.items()}, "evidence": evidence,
           "purpose": "exploratory development transfer, no calibration on September activations"})
    model = seed_model(cache)
    check_identity(model, items[0]["ids"])
    run_batch(model, items, list(dict.fromkeys(arms.values())), DEST / "raw")
    summarize(arms)


def summarize(arms):
    summary = {}
    losses = {}
    for key, arm in arms.items():
        doc = read(DEST / "raw" / (arm.key + ".json"))
        rows = doc["items"]
        tokens = sum(r["tokens"] for r in rows)
        nll = sum(r["nll_sum"] for r in rows) / tokens
        losses[key] = {r["id"]: r["nll_sum"]/r["tokens"] for r in rows}
        wire = sum(sum(r.get("layers", {}).get("encoded_bytes", [])) for r in rows)
        summary[key] = dict(key=arm.key, items=len(rows), tokens=tokens, nll=nll, ppl=math.exp(nll),
                            accuracy=sum(r["correct"] for r in rows) / tokens,
                            rmse=math.sqrt(sum(r["logit_sse"] for r in rows)/sum(r["n_logits"] for r in rows)),
                            route_changed=sum(r["route_changed"] for r in rows)/sum(r["route_total"] for r in rows),
                            return_bytes=int(wire), state_bytes=doc["persistent_state_bytes"],
                            cpu_forward_s=doc["seconds"])
    paired = {}
    for bits in (2, 3):
        for base in ("cr_matched", "v1_cr", "native"):
            k = f"{bits}_cr"
            j = f"{bits}_{base}" if base == "cr_matched" else base
            delta = [v - losses[j][i] for i, v in losses[k].items()]
            # Enumerating all n**n equally likely ordered bootstrap samples eliminates
            # simulation noise. Four (already used) windows give limited sampling evidence.
            draws = [sum(v) / len(delta) for v in product(delta, repeat=len(delta))]
            paired[f"{k}_minus_{j}"] = {
                "mean_nll": sum(delta) / len(delta), "window_nll": delta,
                "window_bootstrap_95": np.quantile(draws, [.025, .975]).tolist(),
            }
    locked(DEST / "summary.json", {"roles": summary, "paired_nll": paired})
    print(json.dumps({"roles": summary, "paired_nll": paired}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=SEP)
    run(parser.parse_args().cache)
