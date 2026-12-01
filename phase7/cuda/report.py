"""Render the completed WP6 host and frozen-operand audits without inferring physical CUDA behavior."""
import json
from pathlib import Path
import hashlib


HERE=Path(__file__).resolve().parent


def read(p):return json.loads(p.read_text())


def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()


def main():
    audit=read(HERE/'audit.json');detail=read(HERE/'remaining.json');host=read(HERE/'host.json')
    gold=read(HERE/'golden_host.json')
    assert audit['full']['source_report_sha256']==detail['screen']==sha(HERE/'host.json')
    assert audit['pinned_sha256']==sha(HERE/'golden_host.json')
    assert all(audit['full']['backend']==b for b in ('cpu',gold['device']))
    results=audit['full']['results']
    passed=sum(x['pass_all'] for a in results.values() for x in a.values());tot=sum(map(len,results.values()))
    tests=sum(len(rows) for m in host['results'].values() for p in m['panels'] for rows in p['arms'].values())
    nout=sum(x['checked_output_elements'] for a in results.values() for x in a.values())
    npack=sum(x['tested_packet_instances'] for a in results.values() for x in a.values())
    golden_words=sum(r['wire_differences'] for rows in gold['results'].values() for r in rows)
    max_decoded=max(z['max_decoded_relative_rms'] for row in results.values() for z in row.values())
    max_history=max(z['max_bank_relative_rms'] for row in results.values() for z in row.values())
    state='PASS on the Apple host translation' if passed==tot and gold['passed'] else 'PARTIAL on the Apple host translation'
    lines=['# WP6 · CUDA source correctness', '',
      f'[E] **{state}.** The revised ordered reduction passed the complete registered screen on {passed}/{tot} arm–architecture pairs. '
      f'The historical and later development fixtures produced {tests:,} per-layer records spanning {npack:,} packet instances and {nout:,} combined coordinates. '
      f'Counts include repeated arms and overlapping fixtures. Across recorded rows, the largest decoded relative RMS was {max_decoded:.3g} and the largest history relative RMS was {max_history:.3g}. Every arm used the original acceptance bounds, an additional whole-packet byte check, '
      'and a reset-and-repeat check. [Full host screen](host.json) · [Independent audit](audit.json)', '',
      f'[E] On the pinned Apple-reference challenge for the two inherited failing codec arms, {golden_words} serialized bytes differed over the 41 OLMoE and 35 Granite pairs at layers 2 and 3. '
      f'The fixed-operand challenge {"passed all its checks" if gold["passed"] else "retained a numerical failure"}. Both floating endpoint predictions were already bit-identical in the frozen arrays. '
      'The repair changes the fitted quantizer’s per-group FP32 summation order. [Original threshold crossings](diagnosis.json) · [Pinned operands](golden/manifest.json) · [Revised challenge](golden_host.json)', '',
      '| Compiled return path | OLMoE | Granite |','|---|---:|---:|']
    def failure_label(count):
        unit='record' if count==1 else 'records'
        return f'fail ({count} {unit})' 
    for k in sorted(results['olmoe']):
        labels=['pass' if results[m][k]['pass_all'] else failure_label(len(results[m][k]['failures'])) for m in ('olmoe','granite')]
        lines.append(f'| `{k}` | '+ ' | '.join(labels)+' |')
    lines.extend(['','[F] Historical arm names use the Phase 6 packet definitions. Names beginning with `p7_` use the frozen group-64 four-bit or rotated group-64 three-bit format and the original Phase 7 factorial predictor/feedback choice. The numerical screen exercises recorded operands on OLMoE layers 0–1, 2–3 and 12–13, and Granite layers 0–1, 2–3 and 20–21. The two-pair control repeats part of the first panel. [Protocol](TESTS.md)', ''])
    if any(detail['remaining'].values()):
        lines.extend(['## Localized remaining differences','',
                      '| Architecture | Arm | Panel | Actual layer | Different bytes | Coordinate failures | Serialized fields sampled |','|---|---|---|---:|---:|---:|---|'])
        for m,items in detail['remaining'].items():
            for q in items:
                for obs in q['detail']['rows']:
                    if obs['wire_differences'] or obs['outside_model_tolerance']:
                        categories=', '.join(sorted({x['field'] for x in obs['first_wire_differences']})) or 'same bytes'
                        lines.append(f"| {m} | `{q['arm']}` | {q['detail']['fixture']['layers']} | {obs['layer']} | {obs['wire_differences']} | {obs['outside_model_tolerance']} | {categories} |")
        lines.extend(['','[E] The remaining-case records distinguish changed packet fields, disagreement already present in the input feedback state and different combined values on re-decoding the emitted packet. Up to 32 coordinates and 32 bytes are listed per failed case/layer. [Field localization and replay](remaining.json)',''])
    if any(detail['remaining'].values()):
        h=read(HERE/'history_probe.json')
        assert h['source']==sha(HERE/'history_probe.py') and h['remaining_sha256']==sha(HERE/'remaining.json')
        trials=[c for cluster in h['cases'].values() for c in cluster]
        explained=sum(c['identical_first_packets'] and c['compiled_bank_reproduced_by_reference_q8_using_compiled_local_decode']
                      and c['compiled_with_reference_history_vs_reference_wire_differences']==0
                      and c['reference_with_compiled_history_vs_compiled_wire_differences']==0 for c in trials)
        lines.extend([f'[E] An explanatory state-swap replay isolated feedback history as the sufficient cause in {explained}/{len(trials)} failed case/panel combinations. '
                      'For each fully explained case, the two first-layer packets agreed. Applying the reference q8 update to the compiled sender’s locally decoded return reproduced its stored q8 codes and scales exactly. '
                      'The reference inverse rotation uses a dense matrix product and the compiled sender’s local decoder uses a butterfly reduction. Their different rounding can cross a q8 code boundary. '
                      'Giving the compiled second encoder the reference history recovered the reference packet exactly. The reverse swap recovered the compiled packet. '
                      'On the eight out-of-tolerance Granite coordinates, independently combining the emitted packet reproduced the offending BF16 values. This was a post-screen diagnosis on the same operands. '
                      '[Swapped states and threshold-crossing examples](history_probe.json) · [Dense inverse](../../phase3/codec.py) · [Compiled inverse and feedback update](../../phase5/cuda/returns.cu)', ''])
    lines.append('[F] The experiment executed a shared CUDA C++ source under a CPU thread-block simulator on the M4. Offline compilation produced SM80 and SM90 PTX. Physical device launches, inter-rank transfer, model-level accuracy on that device and throughput are unmeasured. [Compilation receipts](offline.json) · [Reference and device reproduction commands](README.md)')
    dest=HERE/'REPORT.md'
    text='\n'.join(lines)+'\n'
    if dest.exists():assert dest.read_text()==text
    else:
        with dest.open('x') as f:f.write(text)
    print(f'{passed}/{tot} host cases; {tests} records; portable cases passed={gold["passed"]}')


if __name__=='__main__':main()
