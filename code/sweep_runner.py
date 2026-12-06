"""Run requested sweeps with bounded concurrency; never overwrite completed results."""
import concurrent.futures, itertools, os, subprocess, sys, time, json
from pathlib import Path
root = Path(__file__).resolve().parent.parent
os.chdir(root)
env = os.environ.copy()
env.update(OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', UV_CACHE_DIR=str(root/'.uv-cache'), TMPDIR=str(root/'.tmp'), PYTHONDONTWRITEBYTECODE='1', MPLCONFIGDIR=str(root/'.mplconfig'))
for directory in ('.uv-cache', '.tmp', '.mplconfig'):
    (root / directory).mkdir(exist_ok=True)
tasks=[]
for frac, seed in itertools.product(['0','0.25','0.5','1.0'], range(3)):
    out=f'results/A_frac{frac}_seed{seed}.json'
    tasks.append((out, ['--frac',frac,'--seed',str(seed),'--wd','0.1','--lr','1e-3','--steps','2500']))
for wd, lr, seed in itertools.product(['0','0.1','1.0'], ['3e-4','1e-3','3e-3'], range(3)):
    out=f'results/B_wd{wd}_lr{lr}_seed{seed}.json'
    tasks.append((out, ['--frac','1.0','--seed',str(seed),'--wd',wd,'--lr',lr,'--steps','2500','--dense_until','300']))
def run(task):
    out, args = task
    if Path(out).exists():
        try:
            d=json.loads(Path(out).read_text())
            a=d['args']
            expected={args[i][2:]:args[i+1] for i in range(0,len(args),2)}
            numeric=['frac','seed','wd','lr','steps']
            valid=all(float(a[k])==float(expected[k]) for k in numeric) and a['N']==200 and a['dense_until']==int(expected.get('dense_until',0))
            steps=list(range(10,301,10))+list(range(400,2501,100)) if a['dense_until']==300 else list(range(100,2501,100))
            if valid and [row['step'] for row in d['log']]==steps:
                print('SKIP',out,flush=True); return True
        except (ValueError,KeyError,IndexError,TypeError): pass
    if Path(out).exists():
        print('INVALID existing result; refusing to overwrite', out, flush=True); return False
    print('START',out,flush=True)
    Path('logs').mkdir(exist_ok=True)
    with open('logs/'+Path(out).stem+'.log','w') as log:
        p=subprocess.run([sys.executable,'code/twohop.py',*args,'--out',out],env=env,stdout=log,stderr=subprocess.STDOUT)
    print('END',out,'code',p.returncode,flush=True)
    return p.returncode==0
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
    ok=list(pool.map(run,tasks))
print('FINISHED',sum(ok),'of',len(ok),flush=True)
sys.exit(0 if all(ok) else 1)
