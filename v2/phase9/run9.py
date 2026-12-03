"""Resume the study in stage order; a single supervisor owns the checkpoint directory."""
import fcntl,os,sys,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
def cmd(script,*args):return [sys.executable,'-B',str(H/script),*args]
def run(script,*args):subprocess.run(cmd(script,*args),check=True)
def main():
    if (H/'seal.json').exists():
        run('seal.py');return
    if not (H/'cal.json').exists():run('panels9.py')
    run('calibration.py');run('rank.py')
    if not all((H/'tables'/f'{m}.json').exists() for m in ('olmoe','granite')):run('core9.py')
    run('metal9.py')
    for m in ('olmoe','granite'):run('score.py',m,'dev')
    run('freeze.py')
    for m in ('olmoe','granite'):
        procs=[subprocess.Popen(cmd('score.py',m,'confirm','--workers','2','--worker',str(j))) for j in range(2)]
        if any([p.wait() for p in procs]):raise RuntimeError('Confirmation worker failed')
    run('infer9.py');run('audit9.py');run('report9.py');run('seal.py')
if __name__=='__main__':
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    with (H/'supervisor.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);main()
