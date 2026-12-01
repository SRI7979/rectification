"""Cross-check the two separately written scalar rANS implementations on sampled real nibbles."""
import json
from pathlib import Path

import numpy as np
import torch

import entropy
import fixed


def main():
    out=Path(__file__).resolve().parent/"results"
    reference=entropy.compile_reference()
    answer={}
    for model in ("olmoe","granite"):
        samples=np.load(out/f"entropy_{model}.npz")
        layers,w=samples["sample_codes"].shape[0],samples["sample_codes"].shape[-1]
        count=bits=failures=0
        for l in range(layers):
            for predictive in (False,True):
                idx=3 if predictive else 2
                code=samples["sample_codes"][l,idx]
                fit_counts=samples["fit_counts"][l,idx]
                n=len(code);_,step,f=fixed.calibration(model,l,predictive)
                csize,expected_freq=entropy.stream_sizes(code,fit_counts,reference)
                assert np.array_equal(f,expected_freq)
                value=(torch.from_numpy(code).float()-8)*step
                rows=torch.arange(n);sender=(rows+3)%8
                packet=fixed.encode(value,rows,sender,model,l,predictive)
                decoded,h,lengths=fixed.receive(packet.records,n,model,l,predictive)
                assert torch.equal(value,decoded)
                assert np.array_equal(h,packet.headers) and np.array_equal(lengths,packet.lengths)
                expected=4*((20+csize.astype(np.int64)+3)//4)
                assert np.array_equal(lengths,expected)
                count+=n;bits+=n*w
                # Reader sees only transfer bytes plus declared number of messages and static config.
                for bad in (packet.records[:-1],packet.records.copy()):
                    if len(bad)==len(packet.records):bad[8]^=128
                    try:fixed.receive(bad,n,model,l,predictive)
                    except ValueError:failures+=1
                    else:raise RuntimeError("Accepted malformed length or incompatible header")
        answer[model]={"records":count,"decoded_coordinates":bits,"all_record_sizes_match_reference":True,
                       "malformed_buffer_rejections":failures}
    with (out/"entropy_audit.json").open("w") as f:json.dump(answer,f,indent=2);f.write("\n")
    print(answer)


if __name__=="__main__":main()
