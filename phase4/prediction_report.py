"""Summarize held development SSE, R² and per-expert metrics from streamed experiments."""
import csv
import json
from pathlib import Path
import numpy as np
from prediction_capture import RESULT,save,filehash
from prediction_fit import PROBES

def main():
    layers=[json.loads((RESULT/f"layer{i:02d}.json").read_text()) for i in range(16)]
    def agg(table,name):
        z=np.sum([np.array(x["methods"][name]["doc_energy_residual_quant_count"]) for x in table],axis=0)
        target,pred,quant,n=z.sum(0)
        norm=sum(x["methods"][name]["centered_energy"] for x in table)
        baseline=np.sum([np.array(x["methods"]["zero"]["doc_energy_residual_quant_count"]) for x in table],0)
        weights=sum(x["methods"][name]["param_bytes"] for x in table)
        return dict(layers=[x["layer"] for x in table],r2=1-pred/norm,residual_ratio=pred/target,
            residual_rms=np.sqrt(pred/(n*2048)),return_q_rmse=np.sqrt(quant/(n*2048)),
            quant_ratio=quant/baseline[:,2].sum(),documents_improved=int((z[:,2]<baseline[:,2]).sum()),
            docs=len(z),remote_messages=int(n),n_values=int(n)*2048,replicated_bytes=int(weights),
            doc_relative_quant_sse=(z[:,2]/baseline[:,2]).tolist(),
            calibration_seconds=sum(x["methods"][name]["fit_seconds"] for x in table))
    summary={k:agg(layers,k) for k in layers[0]["methods"]}
    probes=[layers[i] for i in PROBES]
    ref={k:agg(probes,k) for k in probes[0]["methods"]}
    successful=[k for k,v in summary.items() if v["quant_ratio"]<=.95 and v["documents_improved"]>v["docs"]/2 and v["replicated_bytes"]<=64*1024**2]
    minerr=min(summary[k]["quant_ratio"] for k in successful)
    best=min((k for k in successful if summary[k]["quant_ratio"]<=minerr+.02),key=lambda k:summary[k]["replicated_bytes"])
    cheap=min(successful,key=lambda k:summary[k]["replicated_bytes"])
    save(RESULT/"feasibility.json",dict(all_layers=summary,probe_layers=ref,promoted=[cheap,best],calibration_manifest_sha256=filehash(RESULT/"capture.json")))
    with (RESULT/"expert_diagnostics.csv").open("w",newline="") as fp:
        writer=csv.writer(fp);writer.writerow(["layer","method","expert","routes","centered_R2","relative_prediction_SSE"])
        for l in layers:
            for k,v in l["methods"].items():
                for e,((sq,den,energy),count) in enumerate(zip(v["expert_error_centered_energy_energy"],v["expert_counts"])):
                    writer.writerow([l["layer"],k,e,count,1-sq/den if den>0 else "",sq/energy if energy>0 else ""])
    with (RESULT/"layer_diagnostics.csv").open("w",newline="") as fp:
        wr=csv.writer(fp);wr.writerow(["layer","method","messages","R2","relative_prediction_SSE","residual_RMS","relative_quant_SSE",
            "residual_abs_p99","residual_abs_p999","group_range_median","group_range_p99","peak_to_RMS_p99"])
        for l in layers:
            for k,v in l["methods"].items():
                r=agg([l],k);shape=v["residual_shape"]
                wr.writerow([l["layer"],k,r["remote_messages"],r["r2"],r["residual_ratio"],r["residual_rms"],r["quant_ratio"],
                             shape["abs_q"][2],shape["abs_q"][3],shape["group_range_q"][1],shape["group_range_q"][3],shape["row_peak_over_rms_q"][2]])
    print("Gate 2:",cheap,best)
if __name__=="__main__":main()
