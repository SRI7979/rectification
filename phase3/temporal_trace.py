"""Descriptive fixed-trajectory experiments on actual development expert contributions."""
import argparse
import collections
import hashlib
import json
import math
from pathlib import Path

from temporal_core import codec, decode_sketch, encode_sketch, feedback, grouped
import torch


def scalar(x):
    return float(x)


def remote_layers(trace, ranks, nested=False):
    layers = []
    for values, ids in zip(trace["values"], trace["ids"]):
        rows, owners, y, remote = grouped(values, ids, ranks, trace["tokens"], nested)
        layers.append((rows[remote], owners[remote], y[remote]))
    return layers


def assignments(layers, schedule):
    """Separate ownership from the observed source groups, keeping each vector fixed."""
    owners = [o.clone() for _, o, _ in layers]
    if schedule == "physical":
        return owners
    series = collections.defaultdict(list)
    for layer, (rows, _, _) in enumerate(layers):
        ranks_within_token = collections.Counter()
        for j, token in enumerate(rows.tolist()):
            index = ranks_within_token[token]
            ranks_within_token[token] += 1
            series[(token, index)].append((layer, j))
    for (_, index), events in series.items():
        n = len(events)
        half = n // 2
        for i, (layer, j) in enumerate(events):
            if schedule == "ordinal":
                key = 0
            elif schedule == "near":
                key = i // 2
            elif schedule == "far":
                key = half if n % 2 and i == n - 1 else i % max(half, 1)
            elif schedule == "unique":
                key = i
            else:
                raise ValueError(schedule)
            owners[layer][j] = index * len(layers) + key
    return owners


def replay(layers, n_tokens, schedule="physical", gain=1., storage="fp32", rule="constant",
           scale_mode="original", sketch=False):
    owners = assignments(layers, schedule)
    n_states = max(int(o.max()) for o in owners) + 1
    h = layers[0][2].size(1)
    size = n_tokens*n_states
    state = torch.zeros(size, h)
    last = torch.full((size,), -1)
    previous_norm = torch.zeros(size)
    direct = torch.zeros(n_tokens, h, dtype=torch.float64)
    ordinary = torch.zeros_like(direct)
    telescoping = torch.zeros_like(direct)
    histogram = collections.Counter()
    revisit_by_depth, terminal_by_depth = [], []
    independent_plain, total, ages = 0., 0, []
    single_sse = represented_sse = revisited_energy = updated_energy = 0.
    layer_stats = []
    avg_gain, n_gain = 0., 0
    for layer, ((rows, _, raw), owner) in enumerate(zip(layers, owners)):
        keys = rows*n_states+owner
        assert keys.unique().numel() == keys.numel()
        rms = raw.square().mean(1).sqrt()
        y = raw if scale_mode == "original" else raw / rms.clamp_min(1.e-24)[:, None]
        qplain = codec(y)
        old = state[keys]
        prior_layer = last[keys]
        hit = prior_layer >= 0
        age = layer - prior_layer
        lag = age[hit].tolist()
        ages.extend(lag)
        histogram.update(lag)
        revisit_by_depth.append(int(hit.sum()))
        a = feedback(rule, age, y, previous_norm[keys], gain)
        avg_gain += scalar(a[hit].sum())
        n_gain += int(hit.sum())
        u = y + a[:, None]*old
        q = codec(u)
        if sketch:
            q += decode_sketch(*encode_sketch(u - q))
        z = u - q
        saved = z.bfloat16().float() if storage == "bf16" else z
        # q-y = a*old - saved + (saved-z) up to FP32 add/sub rounding.
        direct.index_add_(0, rows, (q-y).double())
        telescoping.index_add_(0, rows, (a.double()[:, None]-1.) * old.double() + saved.double()-z.double())
        ordinary.index_add_(0, rows, (qplain-y).double())
        independent_plain += scalar((qplain-y).double().square().sum())
        single_sse += scalar((q-y).double().square().sum())
        represented_sse += scalar(z.double().square().sum())
        revisited_energy += scalar(old.double().square().sum())
        updated_energy += scalar(saved.double().square().sum())
        total += len(keys)
        state[keys] = saved
        previous_norm[keys] = y.norm(dim=1)
        last[keys] = layer
        layer_stats.append(dict(layer=layer,sends=len(keys),revisits=int(hit.sum()),
                           message_rms=scalar(y.square().mean().sqrt()),
                           outstanding_energy=scalar(state.double().square().sum()),
                           direct_energy=scalar(direct.square().sum()),
                           quant_residual_energy=scalar(z.double().square().sum())))
    visited = int((last >= 0).sum())
    for l in range(len(layers)):
        terminal_by_depth.append(int((last==l).sum()))
    terminal_sse = scalar(state.double().square().sum())
    telescoping -= state.double().reshape(n_tokens,n_states,h).sum(1)
    floor = 1.e-40
    physical_rmse = scalar((direct-telescoping).square().mean().sqrt())
    variance_uncorrelated = math.sqrt(independent_plain/max(terminal_sse,floor))
    return dict(schedule=schedule,gain=gain,storage=storage,rule=rule,sketch=sketch,scale_mode=scale_mode,
                sends=total,visited=visited,terminal=visited,revisiting_sends=total-visited,
                residuals_with_later_opportunity=total-visited,unused_terminal_by_layer=terminal_by_depth,
                revisits_by_layer=revisit_by_depth,delay_histogram=dict(sorted(histogram.items())),
                mean_delay=sum(ages)/len(ages) if ages else None,
                mean_gain_on_revisit=avg_gain/n_gain if n_gain else None,
                ordinary_accum_rmse=scalar(ordinary.square().mean().sqrt()),
                accum_rmse=scalar(direct.square().mean().sqrt()),
                sum_error_improvement=scalar(ordinary.norm())/max(scalar(direct.norm()),floor),
                sqrt_N_over_K=math.sqrt(total/visited),
                heteroscedastic_independent_prediction=variance_uncorrelated,
                plain_sum_energy_over_independent=scalar(ordinary.square().sum())/independent_plain,
                final_state_sum_energy_over_independent=scalar(state.double().reshape(n_tokens,n_states,h).sum(1).square().sum())/max(terminal_sse,floor),
                direct_per_send_rmse=math.sqrt(single_sse/(total*h)),raw_residual_energy=represented_sse,
                reused_fraction_of_written_energy=revisited_energy/max(updated_energy,floor),
                identity_rmse=physical_rmse,layer_stats=layer_stats)


def grouping_control(trace, ranks):
    """Nested groups use identical expert slots and share exactly the coarse ownership schedule."""
    layers = remote_layers(trace, ranks, nested=True)
    T, h = len(trace["tokens"]), trace["values"].shape[-1]
    saved = torch.zeros(T*8, h)
    err = torch.zeros(T, h, dtype=torch.float64)
    ordinary = err.clone()
    counts, subgroups = [], []
    for rows, owners, y in layers:
        keys = 8*rows + owners // (ranks // 8)
        parents, inv, times = keys.unique(sorted=True,return_inverse=True,return_counts=True)
        u = y + saved[keys] / times[inv,None]
        q = codec(u)
        saved[parents] = torch.zeros(len(parents),h).index_add_(0,inv,u-q)
        err.index_add_(0,rows,(q-y).double())
        ordinary.index_add_(0,rows,(codec(y)-y).double())
        counts.append(len(parents))
        subgroups.append(len(keys))
    return dict(ranks=ranks,coarse_state_opportunities=counts,packets=sum(subgroups),
                summed_error_rmse=scalar(err.square().mean().sqrt()),
                ordinary_rmse=scalar(ordinary.square().mean().sqrt()),
                correction_rmse_ratio=scalar(ordinary.norm()/err.norm()))


def energy_transfer(trace, ranks, train_partition):
    """Learn layerwise relative squared errors on one prefix, predict the other."""
    partition = trace["tokens"] // 48
    samples = []
    for which in (train_partition,1-train_partition):
        mask = partition == which
        sub = dict(values=trace["values"][:,mask],ids=trace["ids"][:,mask],tokens=trace["tokens"][mask])
        samples.append(remote_layers(sub,ranks))
    ref, test = samples
    n_train = int((partition==train_partition).sum())
    n_test = len(partition)-n_train
    width = ref[0][2].shape[1]
    states = torch.zeros(n_train*ranks,width)
    ordinary_rates, residual_rates = [], []
    for rows,owner,y in ref:
        keys = rows*ranks+owner
        u = y+states[keys]
        states[keys] = u-codec(u)
        source = y.double().square().sum()
        ordinary_rates.append(float((codec(y)-y).double().square().sum()/source))
        residual_rates.append(float(states[keys].double().square().sum()/source))
    last = torch.full((n_test*ranks,),-1)
    for layer,(rows,owner,y) in enumerate(test):
        last[rows*ranks+owner]=layer
    p_plain=p_cr=0.
    for layer,(rows,owner,y) in enumerate(test):
        energy=y.double().square().sum(1)
        terminal = last[rows*ranks+owner]==layer
        p_plain+=float(energy.sum())*ordinary_rates[layer]
        p_cr+=float(energy[terminal].sum())*residual_rates[layer]
    # Only this independent scoring line consults test quantizer outcomes.
    observed=replay(test,n_test)
    return dict(ranks=ranks,train_prefix=train_partition,test_prefix=1-train_partition,
                predicted_direct_ratio=math.sqrt(p_plain/p_cr),observed=observed["sum_error_improvement"],
                sqrt_N_over_K=observed["sqrt_N_over_K"],train_ordinary_rates=ordinary_rates,
                train_compensated_residual_rates=residual_rates)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    base = Path(__file__).resolve().parent / "temporal_results"
    p.add_argument("--trace", type=Path, default=base/"trace.pt")
    p.add_argument("--out", type=Path, default=base/"replay.json")
    args = p.parse_args()
    torch.set_num_threads(1)
    trace = torch.load(args.trace,weights_only=True)
    results = []
    n = len(trace["tokens"])
    for ranks in (8,16,32,64):
        layers = remote_layers(trace,ranks)
        interventions = [(s,1.,'fp32','constant','original',False) for s in
                         ('physical','ordinal','near','far','unique')]
        interventions.extend([('physical',1.,'fp32','constant','equal_rms',False),
                              ('physical',.75,'bf16','constant','original',False),
                              ('physical',.75,'bf16','age','original',False),
                              ('physical',.75,'bf16','scale','original',False),
                              ('physical',.75,'bf16','stale','original',False),
                              ('physical',0.,'fp32','constant','original',False),
                              ('physical',0.,'fp32','constant','original',True)])
        for intervention in interventions:
            row = replay(layers,n,*intervention)
            row['ranks']=ranks
            results.append(row)
    control = [grouping_control(trace,r) for r in (8,16,32,64)]
    assert all(rec['coarse_state_opportunities']==control[0]['coarse_state_opportunities'] for rec in control)
    assert max(row["identity_rmse"] / max(1.e-24,row["ordinary_accum_rmse"]) for row in results) < 1.e-5
    # Systematic capture includes only two of the eight physical homes. Cross-check
    # by assigning 24 consecutive synthetic home positions to the same fixed slots.
    cycle_trace = dict(trace, tokens=torch.arange(n))
    balanced = []
    for ranks in (8,16,32,64):
        layers = remote_layers(cycle_trace,ranks)
        row = replay(layers,n)
        balanced.append(dict(ranks=ranks,**row))
    held_prefix=[energy_transfer(trace,r,part) for r in (8,16,32,64) for part in (0,1)]
    result = dict(cross_prefix_energy_model=held_prefix,balanced_home_sensitivity=balanced,trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
                  fixed_message=results,nested_grouping=control)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
