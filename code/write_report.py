"""Write a report directly from the recorded per-seed runs."""
import itertools,json,statistics
from pathlib import Path
root=Path(__file__).resolve().parent.parent

def load(name):
    p=root/'results'/name
    return json.loads(p.read_text()) if p.exists() else None
def pct(v): return 'N/A' if v is None else f'{100*v:.2f}%'
def desc(xs):
    xs=[x for x in xs if x is not None]
    return 'N/A' if not xs else f'{pct(statistics.mean(xs))} [{pct(min(xs))}, {pct(max(xs))}]'
def values(runs,g):
    val=[]
    for d in runs:
        logs=[x for x in d['log'] if x[g] is not None]
        if logs:
            first=next((x for x in logs if x['step']==100),logs[0])
            peak=max(logs,key=lambda x:x[g]); val.append((first[g],peak[g],peak['step'],logs[-1][g]))
    return val
def fmt(runs,g):
    vals=values(runs,g)
    if not vals:return 'N/A | N/A | N/A | N/A'
    return ' | '.join([desc([v[0] for v in vals]),desc([v[1] for v in vals]),f'{statistics.mean(v[2] for v in vals):.0f} [{min(v[2] for v in vals)}, {max(v[2] for v in vals)}]',desc([v[3] for v in vals])])
A={f:[d for s in range(3) if (d:=load(f'A_frac{f}_seed{s}.json')) is not None] for f in ['0','0.25','0.5','1.0']}
B={(w,l):[d for s in range(3) if (d:=load(f'B_wd{w}_lr{l}_seed{s}.json')) is not None] for w,l in itertools.product(['0','0.1','1.0'],['3e-4','1e-3','3e-3'])}
I=[load(f'investigate_seed{s}.json') for s in range(3)]
complete=all(len(runs)==3 for runs in list(A.values())+list(B.values()))
text=['# Two-hop sweep results','', ('All requested runs are complete.' if complete else 'INCOMPLETE: only completed runs are shown; seed counts are included below.'), '', 'Runs used the supplied code/twohop.py unchanged, CPU, full batch, 2 OpenMP threads per run, up to four concurrent processes, a local Python environment. Grid A uses learning rate 0.001, weight decay 0.1 and evaluation every 100 steps; Grid B uses fraction 1.0 and evaluation every 10 steps through 300, then every 100 steps. All runs use 2,500 steps and seeds 0–2. Accuracy is strict top-1. Brackets give seed minimum and maximum. A peak is the earliest evaluated step tied for a seed’s maximum; peak steps are summarized across seeds. N/A means no completed runs are available or the subgroup contains no examples.', '', 'The model has four layers, width 128 and four attention heads; the synthetic task has 200 subjects.', '', '## Known discrepancy', '', 'Dense investigation, fraction 1.0 (seeds 0, 1, 2):', '', 'Seed | Step 100 | Peak through step 300 | First peak step | Step 300', '--- | ---: | ---: | ---: | ---:']
for s,d in enumerate(I):
    vals = values([d], 'test_with_id') if d else []
    if vals:
        v=vals[0]; text.append(f'{s} | {pct(v[0])} | {pct(v[1])} | {v[2]} | {pct(v[3])}')
    else:
        text.append(f'{s} | N/A | N/A | N/A | N/A')
text += ['', 'Identity examples contain one bridge-token ID, predict that same token at position 0, and padding appears only after it; changing those later positions left the logits unchanged in a direct causal-mask check. Composed queries are read at their final position. The implementation uses integer IDs, not text tokenization. Its four TransformerEncoder layers begin as identical clones, and the input embeddings and output head are separate. The source description does not specify enough to isolate the cause; no indexing or masking bug was established.', '', '## Grid A', '', 'Fraction | Seeds completed | Subgroup | Step 100 | Peak | Peak step | Final', '--- | ---: | --- | ---: | ---: | ---: | ---:']
for f,runs in A.items():
    for g,label in [('test_with_id','with identity'),('test_without_id','without identity')]: text.append(f'{f} | {len(runs)} | {label} | {fmt(runs,g)}')
text += ['', '## Grid B', '', 'Weight decay | Learning rate | Seeds completed | Step 100 | Peak | Peak step | Final', '---: | ---: | ---: | ---: | ---: | ---: | ---:']
for (w,l),runs in B.items():text.append(f'{w} | {l} | {len(runs)} | {fmt(runs,"test_with_id")}')
base_zero=all(e['test_without_id']==0 for d in A['0'] for e in d['log'])
status=('Partly' if base_zero else 'No') if complete else 'Preliminary: early identity effect not reproduced'
text += ['', '## Comparison with the reported results', '', f'Overall: {status}. The early identity-bridge claim does not reproduce in the completed runs:', '']
for f,post in [('0.25','25%'),('0.5','38%'),('1.0','35%')]:
    vals=values(A[f],'test_with_id'); text.append(f'- Fraction {f}, step 100: reported {post}; this run {desc([v[0] for v in vals])}.')
for f,post in [('0.25','about 7%'),('0.5','about 14%'),('1.0','about 15%')]:
    vals=values(A[f],'test_with_id'); text.append(f'- Fraction {f}, step 2500: reported {post}; this run {desc([v[3] for v in vals])}.')
base=values(A['0'],'test_without_id'); text.append(f'- No identity examples, final: reported 0 of 600; this run {desc([v[3] for v in base])}.')
for f in ['0','0.25','0.5']:
    vals=values(A[f],'test_without_id'); text.append(f'- Fraction {f}, without-identity subgroup: reported exactly 0; step 100 {desc([v[0] for v in vals])}, final {desc([v[3] for v in vals])}.')
text += ['', ('All requested sweep settings are complete.' if complete else 'The unfinished settings have not been measured; their cells show N/A and must not be read as zero. After the current supervisor stops, run `sh code/resume_sweep.sh` from the experiment folder to finish the remaining settings and regenerate these artifacts.'), '', 'The source reports do not specify every architectural, tokenization, data and initialization detail, so the reason for the mismatch and whether the reported fading mechanism applies here remain unexplained. The comparison is limited by these implementation differences.', '']
(root/'outputs/sweep_report.md').write_text('\n'.join(text))
print('Report written')
