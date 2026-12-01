# Native M4 codec reproduction

[F] To regenerate the complete timing and parity report directly from the raw records, run the following in the pinned research environment. The verifier reconstructs the actual layer roles from the common confirmation release, validates the measured source versions, rebuilds traffic-weighted paired rounds and recomputes the predeclared bootstrap endpoints.

```sh
python -B phase8/metal/report.py
```

[D] Hardware measurement requires a Metal-capable M4 environment with PyTorch's native shader compiler and Command Line Tools. The real development captures live at the locations bound by `phase7/integer/fixtures.py`. Regenerate the hash-verified captures before measuring on a new host. Their inputs are the development articles. Keep the Mac lid open and use a quiet research-workload interval for timings. The command labels below use a fresh output directory and preserve the released measurements.

```sh
python -B phase8/open/trace_inputs.py olmoe
python -B phase8/open/trace_inputs.py granite
out=$(mktemp -d)
/usr/bin/caffeinate -i python -B phase8/metal/bench.py baseline --output "$out"
/usr/bin/caffeinate -i python -B phase8/metal/bench.py final --selection phase8/design/metal-final.json --output "$out"
/usr/bin/caffeinate -i python -B phase8/metal/screen.py --output "$out/screen"
/usr/bin/caffeinate -i python -B phase8/metal/entropy_gate.py --output "$out/entropy_gate"
/usr/bin/caffeinate -i python -B phase8/metal/rans.py --output "$out/rans.json"
/usr/bin/caffeinate -i python -B phase8/metal/edge.py --output "$out/boundaries.json"
```

[F] The baseline scorer evolved to support fixed-step rANS after stage 1. Its original source bytes are archived in `phase8/codec/stage1_sources`. The timing harness only references its baseline schedule constructor. Tests, measured source digests, native packet buffers and raw observations are preserved. The command-buffer timer returns synchronized GPU microseconds. The corresponding wall column includes Python dispatch and host synchronization. No host readback or CPU packet parsing occurs within the measured region. [Results](REPORT.md) [Preregistration](PROTOCOL.md)
