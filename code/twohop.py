"""Two-hop curse and identity bridge, rebuilt from the setup in the TDS post (arXiv 2411.16353, 2509.24653).
Tiny GPT trained from scratch on synthetic facts. Test = composed question never seen in training.
Usage: python twohop.py --frac 1.0 --wd 0.1 --lr 1e-3 --seed 0 --steps 2500 --out results/x.json"""
import argparse, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--frac", type=float, default=0.0); p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--seed", type=int, default=0)
p.add_argument("--steps", type=int, default=2500); p.add_argument("--N", type=int, default=200)
p.add_argument("--out", required=True); p.add_argument("--dense_until", type=int, default=0)
a = p.parse_args()
if a.steps < 100 and not (a.steps >= 10 and a.dense_until >= 10):
    p.error("steps must include an evaluation (at step 100, or step 10 with --dense_until)")
if not 0 <= a.frac <= 1 or a.N < 1 or a.steps < 1:
    p.error("frac must be between 0 and 1; N and steps must be positive")
torch.manual_seed(a.seed); dev = "cpu"
N = a.N
SUBJ = list(range(0, N)); BRIDGE = list(range(N, 2 * N)); ANSWER = list(range(2 * N, 3 * N)); R1, R2, PAD = 3 * N, 3 * N + 1, 3 * N + 2
V = 3 * N + 3
rng = np.random.default_rng(a.seed)
pp = rng.permutation(N); qq = rng.permutation(N)
train = [([SUBJ[i], R1], BRIDGE[pp[i]]) for i in range(N)] + [([BRIDGE[j], R2], ANSWER[qq[j]]) for j in range(N)]
chosen = rng.permutation(N)[: int(round(a.frac * N))]
train += [([BRIDGE[j]], BRIDGE[j]) for j in chosen]
test = [([SUBJ[i], R1, R2], ANSWER[qq[pp[i]]]) for i in range(N)]
has_id = np.zeros(N, bool); has_id[chosen] = True   # indexed by bridge id j
test_bridge = pp                                     # subject i goes through bridge pp[i]
L = 3
def pack(ex):
    X = torch.full((len(ex), L), PAD); last = torch.zeros(len(ex), dtype=torch.long); Y = torch.zeros(len(ex), dtype=torch.long)
    for k, (x, y) in enumerate(ex): X[k, :len(x)] = torch.tensor(x); last[k] = len(x) - 1; Y[k] = y
    return X, last, Y
Xtr, ltr, Ytr = pack(train); Xte, lte, Yte = pack(test)

class GPT(nn.Module):
    def __init__(s, V, d=128, h=4, nl=4):
        super().__init__(); s.tok = nn.Embedding(V, d); s.pos = nn.Embedding(L, d)
        s.blocks = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, h, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu"), nl, enable_nested_tensor=False)
        s.ln = nn.LayerNorm(d); s.head = nn.Linear(d, V, bias=False)
    def forward(s, X, last):
        h = s.tok(X) + s.pos(torch.arange(X.shape[1]))
        m = nn.Transformer.generate_square_subsequent_mask(X.shape[1])
        h = s.ln(s.blocks(h, mask=m, is_causal=True))
        return s.head(h[torch.arange(X.shape[0]), last])
model = GPT(V).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
def evaluate():
    model.eval()
    with torch.no_grad():
        tr = (model(Xtr, ltr).argmax(-1) == Ytr).float().mean().item()
        ok = (model(Xte, lte).argmax(-1) == Yte).numpy()
    model.train()
    idb = has_id[test_bridge]
    return dict(train=tr, test=float(ok.mean()), test_with_id=float(ok[idb].mean()) if idb.any() else None,
                test_without_id=float(ok[~idb].mean()) if (~idb).any() else None, n_with=int(idb.sum()), n_without=int((~idb).sum()))
log = []; t0 = time.time()
for step in range(1, a.steps + 1):
    loss = F.cross_entropy(model(Xtr, ltr), Ytr); opt.zero_grad(); loss.backward(); opt.step()
    if step % 100 == 0 or (step <= a.dense_until and step % 10 == 0):
        e = evaluate(); e.update(step=step, loss=float(loss)); log.append(e)
json.dump(dict(args=vars(a), n_train=len(train), log=log, secs=time.time() - t0), open(a.out, "w"))
print(a.out, "final", log[-1], "secs", round(time.time() - t0, 1))
