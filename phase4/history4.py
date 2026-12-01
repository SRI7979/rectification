"""Independent, read-only Phase 3 headline replay from sealed per-item batch outputs."""
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent / "phase3"
RAW = ARCHIVE / "results"
ROLES = ("native", "2_matched", "v1_cr", "2_compact_echo", "2_proposed")
PUBLISHED = {
    "lambada": [17.620, 19.787, 18.857, 18.712, 18.638],
    "wiki": [13.525, 15.636, 15.464, 15.091, 15.102],
    "pg19": [14.370, 15.968, 15.604, 15.421, 15.296],
}


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def replay():
    hashes = read(ARCHIVE / "source_results.sha256.json")["sha256"]
    sources = {}

    def verified(path):
        key = str(path.relative_to(ARCHIVE))
        observed = digest(path.read_bytes())
        if observed != hashes[key]:
            raise ValueError(f"Archived evidence changed: {key}")
        sources[key] = observed
        return read(path)

    freeze = verified(RAW / "freeze.json")
    for filename in ("complete.json", "extra_complete.json"):
        assert verified(RAW / filename)["freeze_sha256"] == sources["results/freeze.json"]
    roles = freeze["roles"]
    assert roles["2_matched"] == roles["2_strongest"]
    output = {}
    for name, published in PUBLISHED.items():
        documents = verified(RAW / f"{name}_inputs.json")["items"]
        lookup = {item["id"]: item for item in documents}
        assert len(lookup) == len(documents)
        names = ROLES + (("2_rotation",) if name == "wiki" else ())
        rows = {role: {} for role in names}
        for file in sorted((RAW / name).glob("batch*/*.json")):
            # Determine membership from actual arm settings without relying on historical filename serialization.
            record = read(file)
            matches = [role for role in names if roles[role] == record["arm"]]
            if not matches:
                continue
            verified(file)
            items = [lookup[i["id"]] for i in record["items"]]
            assert record["input_sha256"] == digest(json.dumps(items, sort_keys=True).encode())
            for role in matches:
                for expected, item in zip(items, record["items"]):
                    assert item["id"] not in rows[role] and item["cluster"] == expected["cluster"]
                    assert item["tokens"] == len(expected["ids"]) - 1
                    rows[role][item["id"]] = item
        clusters = sorted({x["cluster"] for x in documents})
        aggregate = {}
        headline = {}
        for role, items in rows.items():
            assert items.keys() == lookup.keys()
            values = {c: [0, 0.0] for c in clusters}
            for item in items.values():
                cluster = values[item["cluster"]]
                cluster[0] += item["tokens"]
                cluster[1] += item["nll_sum"]
            arr = np.asarray(list(values.values()), dtype=np.float64)
            aggregate[role] = arr
            nt, summed = arr.sum(axis=0)
            headline[role] = dict(targets=int(nt), nll=summed/nt, perplexity=float(np.exp(summed/nt)))
        reproduced = [round(headline[k]["perplexity"], 3) for k in ROLES]
        output[name] = dict(documents=len(clusters), rows=headline, published_3_decimals=published,
                            reproduced_3_decimals=reproduced, rounding_discrepancies={k: dict(reported=x, recomputed=y)
                            for k, x, y in zip(ROLES, published, reproduced) if x != y})
        if name == "wiki":
            assert round(headline["2_rotation"]["perplexity"], 3) == 14.935
        if name == "lambada":
            # The original multiplicity family had three two-sided NLL contrasts.
            # Form paired document loss differences before drawing any sample.
            proposed = aggregate["2_proposed"]
            ordinary = aggregate["2_matched"]
            assert np.array_equal(proposed[:, 0], ordinary[:, 0])
            target = ordinary[:, 0]
            delta = proposed[:, 1] - ordinary[:, 1]
            paired = np.random.default_rng(31003).integers(len(clusters), size=(12000, len(clusters)))
            draws = delta[paired].sum(axis=1) / target[paired].sum(axis=1)
            family = np.quantile(draws, [.05/6, 1-.05/6])
            point = float(delta.sum()/target.sum())
            assert [round(float(v), 5) for v in (point, *family)] == [-.05981, -.08076, -.03857]
            output[name]["matched_paired_NLL"] = dict(
                delta=point, ordinary_95=np.quantile(draws, [.025, .975]).tolist(),
                family_adjusted_95=family.tolist(), comparisons=3, replicates=12000,
                unit="Passage, shared draw across arms; ratio of summed loss to summed target tokens", seed=31003)
    path = HERE / "results" / "historical.json"
    result = dict(description="Reaggregation of published Phase 3 per-item sufficient statistics",
                  datasets=output, checked_archived_sources=sources)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if path.exists() and path.read_text() != payload:
        raise ValueError("Existing Phase 4 historical audit differs")
    path.write_text(payload)
    for dataset, table in output.items():
        print(dataset, table["documents"], [round(table["rows"][r]["perplexity"], 3) for r in ROLES])
    print(output["lambada"]["matched_paired_NLL"])


if __name__ == "__main__":
    replay()
