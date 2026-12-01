"""Rerun the original capability probe, redirecting its report into the current phase."""
from pathlib import Path
import json, shutil, subprocess, sys
from importlib.metadata import version
HERE=Path(__file__).resolve().parent
source=HERE.parent/'phase5/hardware.py'
if __name__=='__main__':
    # The previous script uses __file__ only to select the output directory.
    env={'__file__':str(HERE/'hardware.py'),'__name__':'prior_probe'}
    exec(compile(source.read_bytes(),str(source),'exec'),env)
    env['main']()
    path=HERE/'results/hardware.json'
    data=json.loads(path.read_text());data.update(package_versions={p:version(p) for p in ('torch','transformers','safetensors','pyarrow','numpy','matplotlib')},
        available_disk_at_probe_B=shutil.disk_usage(HERE).free,local_cuda_or_nccl_access=bool(env['torch'].cuda.is_available() and env['torch'].distributed.is_nccl_available()))
    path.write_text(json.dumps(data,indent=2)+'\n')
