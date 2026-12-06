"""Refresh partial artifacts when runs finish; exit after all 39 are complete."""
import os, subprocess, sys, time
from pathlib import Path
root=Path(__file__).resolve().parent.parent
os.chdir(root)
env=os.environ.copy()
env.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', UV_CACHE_DIR=str(root/'.uv-cache'), TMPDIR=str(root/'.tmp'), MPLCONFIGDIR=str(root/'.mplconfig'), XDG_CACHE_HOME=str(root/'.cache'), PYTHONDONTWRITEBYTECODE='1')
previous=None
while True:
    paths=sorted(Path('results').glob('A_frac*_seed*.json'))+sorted(Path('results').glob('B_wd*_seed*.json'))
    state=tuple((str(p),p.stat().st_size) for p in paths)
    if state!=previous:
        commands=[[sys.executable,'code/summarize_sweeps.py'],[sys.executable,'code/write_report.py']]
        if all(subprocess.run(cmd,env=env).returncode==0 for cmd in commands):
            previous=state
            print('Artifacts refreshed for',len(paths),'runs',flush=True)
            if len(paths)==39: break
    time.sleep(30)
