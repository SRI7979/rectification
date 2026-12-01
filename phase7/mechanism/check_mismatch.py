"""Independent, checkpoint-free verification of the historical two-trajectory development replay."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text())


def verify(path):
    data = read(path)
    assert data["scope"] == "historical OLMoE development intervention replay"
    assert data["study_digest"] == sha(HERE / "MISMATCH_DESIGN.md")
    assert data["source"] == sha(HERE / "mismatch.py")
    for p, h in data["sources"].items():
        src = ROOT / p if "/" in p else ROOT / "phase6/sideinfo" / p
        assert h == sha(src), p
    old, new = data["arms"]
    raw = data["articles"]
    assert len(raw) == len({r["cluster"] for r in raw}) == 12
    for j in range(3):
        archive = read(ROOT / f"phase6/sideinfo/results/dev-{j}.json")["rows"]
        for k, r in enumerate(raw[4*j:4*j+4]):
            v = r["ce"]
            for metric, arm in (("loss_original", old), ("loss_injected", new)):
                other = archive[arm]["items"][k]
                assert other["id"] == r["id"] and other["tokens"] == v["targets"]
                assert math.isclose(v[metric], other["nll_sum"], abs_tol=2e-9, rel_tol=0.)
            assert abs(v["loss_injected"] - v["loss_original"] - v["loss_delta"]) < 2e-9
            assert abs(v["linear"] + v["kl"] - v["loss_delta"]) < 2e-9 and v["kl"] >= 0.
            assert v["max_identity_error"] < 2e-10
            for l, h in enumerate(r["layers"]):
                assert h["route_sets"] == v["targets"] + 1
                for name in ("messages", "mismatch_sse", "quantization_sse", "prediction_signal_sse"):
                    assert math.isclose(h[name], archive[new]["layers"][l][name][k], rel_tol=1e-12, abs_tol=0.)
                if l == 0:
                    assert h["block_input"]["delta_sse"] == h["expert_input"]["delta_sse"] == h["route_changed"] == 0
                else:
                    assert h["block_input"] == r["layers"][l-1]["block_output"]
    n = np.array([r["ce"]["targets"] for r in raw])
    summary = data["summary"]
    assert sum(n) == summary["targets"] == 564
    idx = np.random.default_rng(72588).integers(12, size=(20000, 12))
    for k in ("loss_delta", "linear", "kl"):
        q = np.array([r["ce"][k] for r in raw])
        assert math.isclose(q.sum()/n.sum(), summary["ce"][k]["point"])
        assert np.allclose(np.quantile(q[idx].sum(1)/n[idx].sum(1), [.025, .975]),
                           summary["ce"][k]["paired_bootstrap95"], rtol=1e-12, atol=1e-15)
    for l in range(16):
        stack = [r["layers"][l] for r in raw]
        stored = summary["layers"][l]
        assert stored["changed_topk_fraction"] == sum(h["route_changed"] for h in stack)/sum(h["route_sets"] for h in stack)
        for ns in ("block_input", "expert_input", "expert_output", "block_output"):
            h = [k[ns] for k in stack]
            diff = sum(t["delta_sse"] for t in h)
            for metric, den in (("relative", "source_sse"), ("absolute", "elements")):
                assert math.isclose(math.sqrt(diff/sum(t[den] for t in h)), stored[f"{ns}_{metric}_rms"])
    return dict(verified=True, historical_articles=len(raw), next_token_targets=int(n.sum()), direct_route_sets=16*sum(int(i)+1 for i in n), digest=sha(path))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path", nargs="?", type=Path, default=HERE/"mismatch.json")
    print(json.dumps(verify(p.parse_args().path), indent=2))
