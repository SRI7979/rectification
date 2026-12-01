"""Capture fixed gate-weighted expert contributions on two development prefixes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "rectification_v1"))
from runner import seed_model, instrument
from method import Arm, State
import torch


def inputs(count=2, length=48):
    path = ROOT / "rectification_v1/results/dev_inputs.json"
    items = json.loads(path.read_text())["items"][:count]
    return [dict(item, ids=item["ids"][:length]) for item in items], hashlib.sha256(path.read_bytes()).hexdigest()


class Capture(State):
    def __init__(self, mask, positions):
        super().__init__(Arm("grouped", ranks=8), mask)
        self.positions = positions
        self.weighted, self.selected = [], []

    def combine(self, values, ids, nexperts):
        self.weighted.append(values[self.positions].clone())
        self.selected.append(ids[self.positions].to(torch.uint8))
        return super().combine(values, ids, nexperts)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path.home() / "Library/Caches/errorledger-olmoe")
    p.add_argument("--output", type=Path, default=HERE / "temporal_results/trace.pt")
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    items, digest = inputs()
    batch = torch.tensor([x["ids"] for x in items])
    positions = torch.arange(2, batch.numel(), 4)
    state = Capture(torch.ones_like(batch, dtype=torch.bool), positions)
    model = seed_model(args.cache)
    with instrument(model, state):
        model.model(batch, use_cache=False)
    result = dict(values=torch.stack(state.weighted), ids=torch.stack(state.selected), tokens=positions,
                  source=dict(dataset="WikiText-2 validation", input_manifest=digest, items=items,
                              path="8 contiguous ranks; grouped BF16, no quantization", pinned_model="9b0c1aa87e34a20052389dce1f0cf01da783f654"))
    assert result["values"].shape == (16, 24, 8, 2048)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, args.output)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
