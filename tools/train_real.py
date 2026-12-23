"""Trains on real prices with hindsight answers, using Bitfinex before July 2018 only.
python tools/train_real.py PATH_TO/fromBitFinex
Writes results/linkpfn-real.pt (starts from the simulator-trained network), results/control-scratch.pt (same recipe, no simulator) and the small models used as rivals."""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, os.path.dirname(__file__))
from real_data import bitfinex, windows, CUT, N
from linkpfn.load import load; from linkpfn.model import LinkNet, evidence; from linkpfn.baselines import names
G, ONE, VAR, CALM = 'Granger / Engle-Granger', 'cross-correlation / single regression', 'joint regression (VAR)', 'ours by hand: calm joint'
D = windows(bitfinex(sys.argv[1]), step=200, stop=CUT); R = torch.tensor(D['R']); L = torch.tensor(D['L']); off = ~torch.eye(N).bool(); print(len(R), 'windows', L[:, off].mean((0, 1)).numpy().round(3)); torch.set_num_threads(2)
E = []; B = {}; base = load()
with torch.no_grad():
    for a in range(0, len(R), 64):
        e, A, p, n, t = evidence(R[a:a + 64]); E.append((e, A, p)); q = names(t, R[a:a + 64]); q['net'] = base(e, A, p, n)
        for k, v in q.items(): B.setdefault(k, []).append(v)
E = [torch.cat([x[i] for x in E]) for i in range(3)]; B = {k: torch.cat(v) for k, v in B.items()}
def fit(net, steps, lr, path):
    g = torch.Generator().manual_seed(0); net.train(); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3); ema = [p.detach().clone() for p in net.parameters()]
    for i in range(steps):
        for q in opt.param_groups: q['lr'] = lr * min(1, (i + 1) / 30) * max(.05, 1 - i / steps)
        x = torch.randint(len(R), (32,), generator=g); loss = F.binary_cross_entropy_with_logits(net(E[0][x], E[1][x], E[2][x], n)[:, off], L[x][:, off]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        with torch.no_grad(): torch._foreach_lerp_(ema, list(net.parameters()), .02 if i > 50 else .2)
    torch.save(dict(state=dict(zip([k for k, _ in net.named_parameters()], ema)), cfg=net.cfg, steps=steps, windows=len(R)), path); print('saved', path, flush=True)
fit(load(), 600, 3e-4, 'results/linkpfn-real.pt'); torch.manual_seed(0); fit(LinkNet(), 600, 2e-3, 'results/control-scratch.pt')
idle = (R == 0).float().mean(-1); I3 = [(idle[:, :, None] - idle[:, None, :])[:, off], idle[:, :, None].expand(-1, N, N)[:, off], idle[:, None, :].expand(-1, N, N)[:, off]]       # how often each price does not move: follower minus leader, follower, leader
out = {}
for l in range(4):
    y = L[:, off][:, :, l].reshape(-1).numpy(); X = torch.stack([torch.asinh(B[k])[:, off][:, :, l].reshape(-1) for k in (G if l < 3 else ONE,)], -1).numpy(); m = LogisticRegression().fit(X, y); X5 = torch.stack([B['net'][:, off][:, :, l].reshape(-1), *[torch.asinh(B[k])[:, off][:, :, l].reshape(-1) for k in (G, ONE, VAR, CALM)], *[x.reshape(-1) for x in I3]], -1).numpy(); mu, sd = X5.mean(0), X5.std(0); m5 = LogisticRegression().fit((X5 - mu) / sd, y)
    out[l] = dict(granger=[float(m.intercept_[0]), float(m.coef_[0, 0])], stack=[float(m5.intercept_[0]), *map(float, m5.coef_[0])], mu=mu.tolist(), sd=sd.tolist())
json.dump(out, open('results/small_models.json', 'w'), indent=1)
