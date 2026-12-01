"""Recompute the two-rank live report from raw rank records and the matching packet gate."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from fp8_joint_audit import audit as audit_gate


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = ('bf16_bf16', 'fp8_fp8')


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def close(observed, expected):
    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)


def audit(report, gate, workload=HERE / 'workloads.json'):
    report, gate = Path(report), Path(gate)
    data = json.loads(report.read_text())
    external = json.loads(gate.read_text())
    packet_checks = audit_gate(gate)
    assert data['passed'] and data['world'] == 2 and len(data['ranks']) == 2
    assert data['backend'] == external['backend'] and data['joint_gate_sha256'] == digest(gate)
    for name, sha in data['source_sha256'].items():
        assert digest(ROOT / name) == sha, name
    assert data['source_sha256']['phase6/nvidia/fp8_joint.py'] == external['source_sha256']

    width, layers, experts, vocab = (data['architecture'][k] for k in ('width', 'layers', 'experts', 'vocabulary'))
    tiny = data['scope'] == 'random small operator smoke'
    arch = data['model']
    assert arch in ('granite', 'olmoe')
    assert width == (1024 if tiny or arch == 'granite' else 2048)
    assert layers == (2 if tiny else (24 if arch == 'granite' else 16))
    assert experts == (16 if tiny else (32 if arch == 'granite' else 64))
    assert vocab == (128 if tiny else (49152 if arch == 'granite' else 50304))
    assert all(any(g['arm'] == arm and g['width'] == width and g['passed'] for g in external['gates']) for arm in ARMS)
    if tiny:
        assert data['checkpoint_index_sha256'] is None and data['workload_sha256'] is None
    else:
        assert len(data['checkpoint_index_sha256']) == 64 and data['workload_sha256'] == digest(workload)
    ranks = data['ranks']
    prompt, batch, steps = data['prompt'], data['batch_per_rank'], data['generate']
    reps = data['repeats']
    assert reps == len(data['timed_orders']) and (reps == 0) == data['quality_only']
    assert all(sorted(order) == list(ARMS) for order in data['timed_orders'])
    docs = [doc for rank in ranks for doc in rank['documents']]
    assert len(set(docs)) == len(docs) == 2 * batch
    if not tiny:
        assert set(docs) <= {item['id'] for item in json.loads(Path(workload).read_text())['items']}

    for i, rank in enumerate(ranks):
        assert rank['expert_range'] == [i * (experts // 2), (i + 1) * (experts // 2)]
        env = rank['environment']
        for key in ['rank', 'device', 'system', 'torch'] + (['uuid', 'gpu', 'sm'] if data['backend'] == 'nccl' else []):
            assert env[key] == external['devices'][i][key]
        assert len(rank['split_checks']) == 4
        for j, row in enumerate(rank['split_checks']):
            assert row['exact'] and row['arm'] == ARMS[j % 2] and row['one_remote'] == (j >= 2)
            assert row['dispatch_records'] == (3 if j >= 2 and i == 0 else 0)
            assert row['return_records'] == (3 if j >= 2 and i == 1 else 0)

    summaries = data['summary']
    raw_request = {}
    for arm in ('native', *ARMS):
        rows = [rank['quality'][arm] for rank in ranks]
        def total(key):
            return sum(row[key] for row in rows)
        for i, row in enumerate(rows):
            assert row['targets'] == batch * prompt and row['logit_elements'] == vocab * batch * prompt
            assert row['routing_sets'] == layers * batch * prompt
            assert 0 <= row['correct'] <= row['targets'] and 0 <= row['routing_sets_changed'] <= row['routing_sets']
            assert np.isfinite([row['nll_sum'], row['logit_sse'], row['logit_max_abs']]).all()
            assert row['logit_max_abs'] >= 0 and row['logit_sse'] >= row['logit_max_abs'] ** 2
            generated = np.asarray(row['greedy_ids'])
            assert generated.shape == (batch, steps) and ((generated >= 0) & (generated < vocab)).all()
            assert row['greedy_matches'] == (generated == ranks[i]['quality']['native']['greedy_ids']).sum()
        summary = summaries[arm]
        assert summary['targets'] == total('targets')
        close(summary['ppl'], math.exp(total('nll_sum') / total('targets')))
        close(summary['accuracy'], total('correct') / total('targets'))
        close(summary['logit_rmse'], math.sqrt(total('logit_sse') / total('logit_elements')))
        close(summary['routing_changed'], total('routing_sets_changed') / total('routing_sets'))
        if arm == 'native':
            assert total('logit_sse') == total('routing_sets_changed') == 0
            continue

        body = 2 * width if arm == 'bf16_bf16' else width + 2 * (width // 128)
        for i, row in enumerate(rows):
            assert row['exact_replica_logits_routes_greedy']
            b = row['bytes']
            assert b['dispatch_records'] == rows[1 - i]['bytes']['return_records']
            assert b['dispatch_B'] == b['dispatch_records'] * (40 + body)
            assert b['return_B'] == b['return_records'] * (16 + body)
            assert b['count_B'] == 8 * layers * steps
            assert 0 <= b['dispatch_padding_B'] <= 21 * b['dispatch_records'] and b['dispatch_padding_B'] % 3 == 0
        combined = {k: sum(row['bytes'][k] for row in rows) for k in rows[0]['bytes']}
        assert combined == summary['all_rank_application_bytes']
        assert summary['total_application_B_including_counts'] == sum(combined[k] for k in ('dispatch_B', 'return_B', 'count_B'))

        timings = [rank['timing'][arm] for rank in ranks]
        assert all(len(t) == reps for t in timings)
        if not reps:
            assert 'request_p50_p95_ms' not in summary
            continue
        for t0, t1 in zip(*timings):
            for key in ('slowest_rank_request_ms', 'slowest_rank_ttft_ms', 'slowest_rank_itl_ms'):
                assert t0[key] == t1[key]
            assert len(t0['slowest_rank_itl_ms']) == steps - 1
            for i, t in enumerate((t0, t1)):
                assert t['bytes'] == rows[i]['bytes']
        request = np.array([t['slowest_rank_request_ms'] for t in timings[0]])
        ttft = np.array([t['slowest_rank_ttft_ms'] for t in timings[0]])
        itl = np.array([t['slowest_rank_itl_ms'] for t in timings[0]]).flatten()
        raw_request[arm] = request
        for key, series in (('request', request), ('ttft', ttft), ('itl', itl)):
            assert np.isfinite(series).all() and (series > 0).all()
            close(summary[key + '_p50_p95_ms'], np.percentile(series, [50, 95]))
        close(summary['prefill_tokens_s'], 2 * batch * prompt * 1000 / np.median(ttft))
        close(summary['decode_tokens_s'], 2 * batch * 1000 / np.median(itl))

    if reps:
        delta = raw_request['fp8_fp8'] - raw_request['bf16_bf16']
        boot = np.random.default_rng(67345).choice(delta, size=(5000, reps), replace=True)
        paired = data['paired_request_fp8_minus_bf16']
        close(paired['median_delta_ms'], np.median(delta))
        close(paired['paired_bootstrap95_median_delta_ms'], np.quantile(np.median(boot, axis=1), [.025, .975]))
    else:
        assert data['paired_request_fp8_minus_bf16'] is None
    return dict(model=arch, scope=data['scope'], backend=data['backend'], targets=2 * batch * prompt,
                rank_max_timing_repeats_per_arm=reps, gate_cells=packet_checks['gate_cells'],
                application_bytes={k: summaries[k]['total_application_B_including_counts'] for k in ARMS},
                report_sha256=digest(report), gate_sha256=digest(gate))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', nargs='+', type=Path)
    parser.add_argument('--joint-gate', required=True, type=Path)
    parser.add_argument('--workload', default=HERE / 'workloads.json', type=Path)
    args = parser.parse_args()
    print(json.dumps([audit(path, args.joint_gate, args.workload) for path in args.reports], indent=2))
