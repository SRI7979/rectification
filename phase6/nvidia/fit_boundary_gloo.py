"""Run the compiled host translation between real Gloo processes for ordered-codec parity."""
import sys
from pathlib import Path
from unittest.mock import patch

import adapter
import fit_boundary as ordered
import device_codec as dc
import dist_runner


def register():
    ordered.register()
    dense=dist_runner.CpuCodec
    def cpu_codec(name,width,world):
        if name in ordered.CANDIDATES:
            with patch.object(dc,'source',ordered.source):
                return dc.Host6(ordered.CANDIDATES[name],width,world)
        return dense(name,width,world)
    dist_runner.CpuCodec=cpu_codec
    version=dist_runner.software
    path=Path(__file__).resolve()
    dist_runner.software=lambda backend:version(backend)|{str(path.relative_to(dc.ROOT)):dc.sha(path)}


if __name__=='__main__':
    if sys.argv[1] not in ('trace','verify') or 'bench' in sys.argv:
        raise SystemExit('Choose trace correctness or verify')
    if sys.argv[1]=='trace' and ('--backend' not in sys.argv or sys.argv[sys.argv.index('--backend')+1]!='gloo'):
        raise SystemExit('The host translation requires Gloo')
    adapter.register=register
    adapter.main()
