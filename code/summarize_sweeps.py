"""Summarize the completed JSON runs, including absent subgroups as empty cells."""
import csv, itertools, json, statistics
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
# The sandbox blocks system_profiler; bundled Matplotlib fonts suffice.
import subprocess
_check_output = subprocess.check_output
def _font_safe_check_output(cmd, *args, **kwargs):
    if cmd and cmd[0] == 'system_profiler':
        raise OSError('system_profiler unavailable in sandbox')
    return _check_output(cmd, *args, **kwargs)
subprocess.check_output = _font_safe_check_output
try:
    import matplotlib.pyplot as plt
finally:
    subprocess.check_output = _check_output
import numpy as np
root=Path(__file__).resolve().parent.parent

def load(name):
    p=root/'results'/name
    return json.loads(p.read_text()) if p.exists() else None
def stats(xs):
    xs=[v for v in xs if v is not None]
    return [statistics.mean(xs),min(xs),max(xs)] if xs else [None]*3
def aggregate(runs, group):
    records=[]
    for d in runs:
        entries=[e for e in d['log'] if e[group] is not None]
        if not entries: continue
        first=next((e for e in entries if e['step']==100),entries[0])
        peak=max(entries,key=lambda e:e[group])
        records.append((first[group],first['step'],peak[group],peak['step'],entries[-1][group]))
    return sum((stats([r[i] for r in records]) for i in range(5)),[])
names=['step100_accuracy','step100_step','peak_accuracy','peak_step','final_accuracy']
columns=[f'{group}_{n}_{s}' for group in ['with_id','without_id'] for n in names for s in ['mean','min','max']]
As={}; Bs={}
for f in ['0','0.25','0.5','1.0']:
    As[f]=[d for s in range(3) if (d:=load(f'A_frac{f}_seed{s}.json')) is not None]
for w,l in itertools.product(['0','0.1','1.0'],['3e-4','1e-3','3e-3']):
    Bs[w,l]=[d for s in range(3) if (d:=load(f'B_wd{w}_lr{l}_seed{s}.json')) is not None]
for path, groups, keys in [('summary_A.csv',As,['frac']),('summary_B.csv',Bs,['wd','lr'])]:
    with (root/'results'/path).open('w',newline='') as fp:
        writer=csv.writer(fp); writer.writerow(keys+['seeds_completed']+columns)
        for key,runs in groups.items():
            writer.writerow(([key] if isinstance(key,str) else list(key))+[len(runs)]+aggregate(runs,'test_with_id')+aggregate(runs,'test_without_id'))
fig,axes=plt.subplots(1,2,figsize=(13,4.6),sharey=True,layout='constrained')
max_a=max((e[g] for runs in As.values() for d in runs for e in d['log'] for g in ['test_with_id','test_without_id'] if e[g] is not None),default=0)
ymax=min(1, max(0.02, max_a*1.15))
for ax,group,title in zip(axes,['test_with_id','test_without_id'],['Bridges with identity examples','Bridges without identity examples']):
    for frac,runs in As.items():
        if not runs or runs[0]['log'][0][group] is None: continue
        steps=[e['step'] for e in runs[0]['log']]
        ys=np.array([[e[group] for e in d['log']] for d in runs])
        line,=ax.plot(steps,ys.mean(axis=0),label=f'Fraction {frac}',color={'0':'C0','0.25':'C1','0.5':'C2','1.0':'C3'}[frac])
        ax.fill_between(steps,ys.min(axis=0),ys.max(axis=0),color=line.get_color(),alpha=.16)
    ax.set(title=title,xlabel='Training step',ylim=(0,ymax)); ax.grid(alpha=.25)
    if ax.lines: ax.legend()
axes[0].set_ylabel('Strict top-1 accuracy')
if any(len(runs)<3 for runs in As.values()): fig.suptitle('Incomplete: available seeds only')
fig.savefig(root/'figures/A_curves.png',dpi=180); plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(10,4.2),layout='constrained')
wds=['0','0.1','1.0']; lrs=['3e-4','1e-3','3e-3']
max_b=max((e['test_with_id'] for runs in Bs.values() for d in runs for e in d['log']),default=0)
scale=max(0.01,max_b)
for ax,kind in zip(axes,['final','peak']):
    mat=np.array([[(statistics.mean([(d['log'][-1]['test_with_id'] if kind=='final' else max(e['test_with_id'] for e in d['log'])) for d in Bs[w,l]]) if Bs[w,l] else np.nan) for l in lrs] for w in wds])
    im=ax.imshow(mat,vmin=0,vmax=scale,cmap='viridis',aspect='auto')
    for i,j in itertools.product(range(3),range(3)):
        ax.text(j,i,('N/A' if np.isnan(mat[i,j]) else f'{mat[i,j]:.1%}'),ha='center',va='center',color='white' if not np.isnan(mat[i,j]) and mat[i,j]<scale*.55 else 'black')
    ax.set(xticks=range(3),xticklabels=lrs,yticks=range(3),yticklabels=wds,xlabel='Learning rate',ylabel='Weight decay',title=f'{kind.title()} accuracy (mean of seeds)')
fig.colorbar(im,ax=axes,label='Strict top-1 accuracy',shrink=.8)
if any(len(runs)<3 for runs in Bs.values()): fig.suptitle('Incomplete: available seeds only')
fig.savefig(root/'figures/B_heatmap.png',dpi=180); plt.close(fig)
print('Summaries and figures written')
