"""ErrorLedger: synthetic, open-loop communication error experiments.
Not an LLM benchmark. No GPU/network speed claims. Python 3 + NumPy.
"""
import argparse
import csv
from pathlib import Path
import numpy as np


def quantize(x, bits, mode, group=32, step=0.25):
    """Return reconstructed values; no actual low-bit packing.
    fixed: unbounded uniform lattice (mathematical control, not a bit format).
    group: symmetric groupwise integer quantization; 2 bits use 3 levels.
    """
    if mode == 'fixed':
        return np.rint(x / step) * step
    if bits < 2 or x.shape[-1] % group:
        raise ValueError('group quantization needs bits >= 2 and divisible dimension')
    limit = 2 ** (bits - 1) - 1
    a = x.reshape(*x.shape[:-1], -1, group)
    scale = np.max(np.abs(a), axis=-1, keepdims=True) / limit
    scale = np.where(scale == 0, 1.0, scale)
    return (np.clip(np.rint(a / scale), -limit, limit) * scale).reshape(x.shape)


def run(seed=0, tokens=64, gpus=8, fanout=4, layers=48, dim=128,
        bits=4, mode='group', gamma=1.0):
    if not 1 <= fanout <= gpus:
        raise ValueError('fanout must be between 1 and gpus')
    rng = np.random.default_rng(seed)
    r = np.zeros((tokens, gpus, dim))
    seen = np.zeros((tokens, gpus), dtype=bool)
    true = np.zeros((tokens, dim))
    plain = true.copy()
    compensated = true.copy()
    history = true.copy()  # sum of (1-gamma)*previous ledgers at sends
    revisits = 0
    total = 0
    rows = np.arange(tokens)[:, None]
    for layer in range(layers):
        # Random distinct virtual senders per token. Not real MoE traces.
        # Fix the order as well as the selected set: Gaussian message slots and
        # residuals are paired by position. argpartition's order varies by CPU.
        gpu = np.argsort(rng.random((tokens, gpus)), axis=1)[:, :fanout]
        idx = (rows, gpu)
        revisits += int(seen[idx].sum())
        total += tokens * fanout
        seen[idx] = True
        # Same synthetic expert contributions for all methods.
        y = rng.normal(size=(tokens, fanout, dim)) / np.sqrt(fanout)
        old = r[idx].copy()
        q0 = quantize(y, bits, mode)
        u = y + gamma * old
        q1 = quantize(u, bits, mode)
        r[idx] = u - q1
        history += ((1-gamma)*old).sum(axis=1)
        true += y.sum(axis=1)
        plain += q0.sum(axis=1)
        compensated += q1.sum(axis=1)
    # Exact algebraic identity on the SAME sequence of unquantized messages.
    # With leaky feedback, discarded residuals also contribute to total error.
    discrepancy = np.max(np.abs((compensated-true) + r.sum(axis=1) + history))
    if discrepancy > 1e-10:
        raise AssertionError(f'ledger identity failed: {discrepancy}')
    rmse = lambda a: float(np.sqrt(np.mean(a*a)))
    p, c = rmse(plain-true), rmse(compensated-true)
    return dict(seed=seed,gpus=gpus,fanout=fanout,layers=layers,bits=bits,mode=mode,
                gamma=gamma,revisit_fraction=revisits/total,plain_rmse=p,ledger_rmse=c,
                improvement_ratio=p/c if c else float('inf'),identity_max_abs=discrepancy)


def nonlinear_example():
    # Two runs see different inputs after the first quantized layer.
    # Even perfect cancellation of direct message errors does not cancel changes
    # to the messages computed by later nonlinear layers.
    ref = approx = residual = 0.0
    direct = 0.0
    for _ in range(4):
        f = lambda x: 0.4 + 0.5 * np.tanh(x)
        ref += f(ref)
        y = f(approx)
        u = y + residual
        sent = float(np.rint(u))
        residual = u - sent
        direct += sent-y
        approx += sent
    assert abs(direct + residual) < 1e-12
    return ref, approx, direct, residual


def self_test():
    for mode in ('fixed','group'):
        for gamma in (0.,.5,1.):
            a = run(seed=17, tokens=5,gpus=8,fanout=3,layers=10,dim=32,mode=mode,gamma=gamma)
            if gamma == 0:
                assert a['plain_rmse'] == a['ledger_rmse']
    print('Self-tests passed: telescoping, leakage identity, gamma=0 baseline.')
    ref, approx, direct, residual = nonlinear_example()
    print(f'Nonlinear example: reference={ref:.6f}, quantized={approx:.6f}, direct error={direct:.6f}, outstanding ledger={residual:.6f}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', default='results.csv')
    p.add_argument('--seeds', type=int, default=5)
    args = p.parse_args()
    self_test()
    results = []
    for mode,bits in [('fixed',0),('group',8),('group',4),('group',3),('group',2)]:
        for gpus,fanout in [(8,4),(32,4),(32,8)]:
            rows = [run(seed=s,gpus=gpus,fanout=fanout,bits=bits,mode=mode) for s in range(args.seeds)]
            results.extend(rows)
            avg = lambda key: np.mean([r[key] for r in rows])
            label = 'fixed lattice' if mode=='fixed' else f'{bits}-bit integer'
            print(f'{label:14s} GPUs={gpus:2d} fanout={fanout} revisit={avg("revisit_fraction"):.1%} plain RMSE={avg("plain_rmse"):.5f} ledger RMSE={avg("ledger_rmse"):.5f} ratio={avg("improvement_ratio"):.2f}x')
    with open(args.output,'w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
    print('Saved',Path(args.output).resolve())

if __name__=='__main__':
    main()
