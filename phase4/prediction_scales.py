"""Read fitted binary16 slopes and signed intercepts from the frozen 784-byte dev return packets."""
import json
from pathlib import Path

import numpy as np
import torch

from prediction import grouped
from prediction_api import weights
from prediction_capture import H, HERE, RESULT, filehash, save
from prediction_fit import WIRE, load, paths
from codec import HEAD, decode, packet, parts

NAMES = ("zero", "mean", "shared32")
FIELDS = ("slope", "intercept")
PROBS = np.array([0.0, .001, .01, .1, .25, .5, .75, .9, .99, .999, 1.0])


def summarize(hist):
    # The histogram is indexed by the exact 16 transmitted bits.
    bits = np.flatnonzero(hist).astype("<u2")
    counts = hist[bits]
    values = bits.view("<f2").astype(np.float64)
    assert len(values) and np.isfinite(values).all()
    order = np.argsort(values, kind="stable")
    vals = values[order]
    freqs = counts[order]
    cumulative = np.cumsum(freqs)
    n = int(cumulative[-1])
    positions = (n - 1) * PROBS
    lo = np.floor(positions).astype(int)
    hi = np.ceil(positions).astype(int)
    lower = vals[np.searchsorted(cumulative, lo, side="right")]
    upper = vals[np.searchsorted(cumulative, hi, side="right")]
    quantiles = lower + (positions - lo) * (upper - lower)
    return dict(
        observations=n, distinct_bit_patterns=len(bits),
        positive_zero=int(hist[0]), negative_zero=int(hist[32768]),
        negative=int(counts[values < 0].sum()), positive=int(counts[values > 0].sum()),
        q=quantiles.tolist(), mean=float(np.dot(vals, freqs) / n),
    )


def empty_hist():
    return np.zeros((2, 65536), dtype=np.int64)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    code_bytes, param_bytes, header_bytes = parts(WIRE, H)
    groups = H // WIRE.group
    assert (code_bytes, param_bytes, header_bytes, groups) == (512, 256, 16, 64)
    by_layer = []
    pooled = {name: empty_hist() for name in NAMES}
    total_messages = 0
    manifest = HERE / "results" / "dev.json"
    docs = json.loads(manifest.read_text())["items"]
    for layer in range(16):
        dev = load("dev", layer)
        row, sender, y = paths(dev)
        header_rows = dev["rows"][row].long()
        assert len(dev["document"].unique()) == len(docs)
        results = {}
        for name in NAMES:
            pred = grouped(dev["h"], dev["experts"].long(), dev["gates"], weights(name, layer), row, sender)
            residual = y - pred
            hist = empty_hist()
            quant_sse = 0.
            for start in range(0, len(y), 96):
                sl = slice(start, start+96)
                wire = packet(residual[sl], WIRE, header_rows[sl], sender[sl], layer)
                assert wire.shape[1] == 784
                metadata = wire[:, header_bytes+code_bytes:].copy().view("<u2")
                assert metadata.shape == (len(wire), groups * len(FIELDS))
                slopes, offsets = np.split(metadata, [groups], axis=1)
                for i, field in enumerate((slopes, offsets)):
                    hist[i] += np.bincount(field.ravel(), minlength=65536)
                # Independent decoder using explicit 2-bit packing and the extracted fields.
                packed = wire[:, header_bytes:header_bytes+code_bytes]
                shifts = 2 * np.arange(4, dtype=np.uint8)
                ids = ((packed[:, :, None] >> shifts) & 3).reshape(-1, groups, 32)
                decoded = ids * slopes.view("<f2").astype("f4")[:, :, None] + offsets.view("<f2").astype("f4")[:, :, None]
                decoded = torch.from_numpy(decoded.reshape(len(wire), H))
                assert torch.equal(decoded, decode(wire, WIRE, H))
                head = wire[:, :16].copy().view(HEAD).ravel()
                assert ((head["layer"] == layer) & (head["log_group"] == 5) & (head["scale_bytes"] == 2)).all()
                quant_sse += (decoded + pred[sl] - y[sl]).square().sum(dtype=torch.float64).item()
            recorded = json.loads((RESULT/f"layer{layer:02d}.json").read_text())["methods"][name]
            previous = sum(v[2] for v in recorded["doc_energy_residual_quant_count"])
            assert np.isclose(quant_sse, previous, rtol=2.e-6, atol=0)
            assert (hist.sum(axis=1) == len(y) * groups).all()
            pooled[name] += hist
            results[name] = {field: summarize(hist[i]) for i, field in enumerate(FIELDS)}
        total_messages += len(y)
        by_layer.append(dict(layer=layer, messages=len(y), stats=results))
    summary = {name: {f: summarize(hist[i]) for i, f in enumerate(FIELDS)} for name, hist in pooled.items()}
    out = dict(
        corpus="All remote sender groups from original grouped-BF16 development traces",
        documents=len(docs), positions=sum(len(doc["ids"]) for doc in docs), messages=total_messages,
        format="784-byte fitted offset packet, 64 groups of 32, 2-bit codes, FP16 slope and signed FP16 intercept",
        probs=PROBS.tolist(), estimator="Component-group weighted, linear order-statistic quantiles, exact histogram of wire FP16 bits",
        pooled=summary, per_layer=by_layer,
        evidence_sha256=dict(source=filehash(Path(__file__)), dev_manifest=filehash(manifest), fit_replay=filehash(RESULT/"replay.json")),
    )
    save(RESULT/"wire_scales.json", out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
