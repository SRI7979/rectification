"""Capture complete wire records, publishing one atomic NPZ per development article."""
import fcntl
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "phase8/codec"))
import live

@torch.inference_mode()
def run(model):
    articles = json.loads((ROOT / "phase8/codec/dev/articles.json").read_text())["items"]
    net = None
    for index, article in enumerate(articles):
        folder = HERE / "captures" / model
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{index:02}.npz"
        if target.exists():
            with np.load(target) as data:
                assert str(data["article"]) == article["id"]
            continue
        if net is None:
            net = live.prior.load(model, 2)
        records = {}
        original = live.packets.legacy.encode
        def observe(x, ids, gates, extra, rows, peer, layer, fmt, returning=False):
            wire = original(x, ids, gates, extra, rows, peer, layer, fmt, returning)
            assert fmt == "fp8"
            key = f"{layer:02}_{'combine' if returning else 'dispatch'}_{wire.shape[1]}"
            records.setdefault(key, []).append(wire)
            return wire
        ids = article["ids" if model == "olmoe" else "granite_ids"]
        batch = live.prior.shared.runner.Batch(net, [dict(id=article["id"], cluster=article["cluster"], ids=ids)], HERE)
        method = live.Method("fp8_fp8", tuple(live.baselines(model)["fp8_fp8"]))
        def init(m, mask, arch, endpoint): return live.State(m, mask, arch, None)
        with patch.object(live.prior, "State", init), patch.object(live.packets.legacy, "encode", observe), patch.object(live.prior.side, "encode", observe):
            for _, _, state in live.prior.outputs(net, model, batch, [method]):
                for layer, counts in enumerate(state.layers):
                    for leg, field in [("dispatch","dispatch_bytes"),("combine","return_bytes")]:
                        chunks = [w for k, ws in records.items() if k.startswith(f"{layer:02}_{leg}_") for w in ws]
                        assert sum(w.nbytes for w in chunks) == counts[field][0]
                        assert sum(len(w) for w in chunks) == counts["messages"][0]
        tmp = target.with_suffix(".partial")
        with tmp.open("wb") as stream:
            np.savez(stream, article=article["id"], **{k:np.concatenate(ws) for k,ws in records.items()})
        os.replace(tmp,target)
        print(model,index,flush=True)

if __name__ == "__main__":
    with (HERE / "captures.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        for model in ("olmoe","granite"): run(model)
