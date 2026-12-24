"""Does knowing how much each coin trades help find who leads whom?
python tools/activity.py train PATH_TO/fromBitFinex     trains on Bitfinex, 2016 to March 2021
python tools/activity.py exam 2022-01:2023-12           marks everything on Binance months that nothing here has seen

PASS MARKS, written down on 24 December 2026 before the exam was run. Score: AUC for one-minute lead-lag links.
Each difference must have its whole 95% range above zero.
  1. The network with activity beats both one-line rules.
  2. It beats the same network without activity.
  3. It beats the best simple model fitted on the same clues.
If 1 and 2 pass but 3 fails, the clues matter and the network does not."""
import json, os, sys, warnings
import numpy as np, pandas as pd, torch, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results'); sys.path[:0] = [os.path.join(HERE, '..'), HERE]; warnings.filterwarnings('ignore')
from real_data import bitfinex_money, binance, windows, traded, N
from linkpfn.load import load; from linkpfn.model import LinkNet, evidence, activity; from linkpfn.baselines import names; from linkpfn.score import auc, calibration
OFF = ~np.eye(N, dtype=bool); G, ONE, VAR, CALM = 'Granger / Engle-Granger', 'cross-correlation / single regression', 'joint regression (VAR)', 'ours by hand: calm joint'
NET, OLD, LIN, TREE = 'network + activity', 'network, prices only', 'simple model + activity (straight lines)', 'simple model + activity (decision trees)'
IDLE, POOR = 'rule: the one that moves less often follows', 'rule: the one that trades less follows'


def clues(P, M, **kw):
    """Everything the methods look at, for every window."""
    D = windows(P, **kw); R = torch.tensor(D['R']); m = traded(M, D); V = activity(m); ev, B = [], {}
    with torch.no_grad():
        for a in range(0, len(R), 64):
            e, A, p, n, t = evidence(R[a:a + 64]); ev.append((e, A, p))
            for k, v in names(t, R[a:a + 64]).items(): B.setdefault(k, []).append(v)
    B = {k: torch.cat(v).numpy()[:, OFF] for k, v in B.items()}; idle = (D['R'] == 0).mean(-1); v = V.numpy()
    two = lambda x: [np.broadcast_to(x[:, :, None], (len(x), N, N))[:, OFF], np.broadcast_to(x[:, None], (len(x), N, N))[:, OFF]]      # follower, leader
    X = [np.stack([*[np.arcsinh(B[k][..., l]) for k in (G, ONE, VAR, CALM)], *two(idle), *two(v[..., 0]), *two(v[..., 1])], -1) for l in range(4)]
    a, b = two(idle); c, d = two(v[..., 0]); rules = {IDLE: np.repeat((a - b)[..., None], 4, -1), POOR: np.repeat((d - c)[..., None], 4, -1), G: B[G]}
    return dict(D=D, ev=[torch.cat([x[i] for x in ev]) for i in range(3)] + [n], V=V, X=X, rules=rules, Y=D['L'][:, OFF], L=torch.tensor(D['L']))


def fit(net, C, use, steps=600, lr=3e-4, seed=0):
    g = torch.Generator().manual_seed(seed); net.train(); opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3); ema = [p.detach().clone() for p in net.parameters()]; e, A, p, n = C['ev']
    for i in range(steps):
        for q in opt.param_groups: q['lr'] = lr * min(1, (i + 1) / 30) * max(.05, 1 - i / steps)
        x = torch.randint(len(e), (32,), generator=g); loss = F.binary_cross_entropy_with_logits(net(e[x], A[x], p[x], n, C['V'][x] if use else None)[:, OFF], C['L'][x][:, OFF]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        with torch.no_grad(): torch._foreach_lerp_(ema, list(net.parameters()), .02 if i > 50 else .2)
    with torch.no_grad():
        for q, v in zip(net.parameters(), ema): q.copy_(v)
    return net.eval()


def run(net, C, use):
    e, A, p, n = C['ev']
    with torch.no_grad(): return torch.cat([torch.sigmoid(net(e[a:a + 64], A[a:a + 64], p[a:a + 64], n, C['V'][a:a + 64] if use else None)) for a in range(0, len(e), 64)]).numpy()[:, OFF].astype(float)


def fit_simple(C):
    from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import HistGradientBoostingClassifier
    out = {}
    for l in range(4):
        X = C['X'][l].reshape(-1, C['X'][l].shape[-1]); y = C['Y'][..., l].ravel(); mu, sd = X.mean(0), X.std(0) + 1e-9; m = LogisticRegression(max_iter=1000).fit((X - mu) / sd, y); out[f'lin{l}'] = np.concatenate([m.intercept_, m.coef_[0], mu, sd])
        t = HistGradientBoostingClassifier(max_iter=150, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1., random_state=0).fit(X, y); rows = []
        for q in t._predictors:
            z = q[0].nodes; o = len(rows); rows += [(v['value'], v['feature_idx'], v['num_threshold'], v['left'] + o, v['right'] + o, v['is_leaf'], i == 0) for i, v in enumerate(z)]
        out[f'tree{l}'] = np.array(rows, float); out[f'base{l}'] = np.array(t._baseline_prediction).ravel()
    return out


def simple(S, C):
    sig = lambda x: 1 / (1 + np.exp(-x)); lin, tree = [], []
    for l in range(4):
        X = C['X'][l]; k = X.shape[-1]; w = S[f'lin{l}']; lin.append(sig(w[0] + ((X - w[1 + k:1 + 2 * k]) / w[1 + 2 * k:]) @ w[1:1 + k]))
        T = S[f'tree{l}']; Z = X.reshape(-1, k); tot = np.full(len(Z), S[f'base{l}'][0])
        for r in np.where(T[:, 6] == 1)[0]:
            at = np.full(len(Z), r)
            while (live := T[at, 5] == 0).any(): u = at[live]; at[live] = np.where(Z[live, T[u, 1].astype(int)] <= T[u, 2], T[u, 3], T[u, 4]).astype(int)
            tot += T[at, 0]
        tree.append(sig(tot).reshape(X.shape[:-1]))
    return np.stack(lin, -1), np.stack(tree, -1)


def exam(C, S, path=None, title=''):
    Y = C['Y']; M = len(Y); a = lambda s, y, l: auc(s[..., l].ravel(), y[..., l].ravel()); block = np.arange(M) // 20; nb = block.max() + 1; rng = np.random.default_rng(1); draws = [np.concatenate([np.where(block == b)[0] for b in rng.integers(0, nb, nb)]) for _ in range(300)]
    print(f"{title}{M} windows. Real links: " + ', '.join(f'{k} {100 * Y[..., l].mean():.1f}%' for l, k in enumerate(('one minute', 'two', 'three', 'pull-back'))) + '\n'); print(f"{'AUC (0.5 = guessing)':46s}{'1 min':>8s}{'2 min':>8s}{'3 min':>8s}{'pull-back':>11s}")
    res = dict(windows=M, share=Y.mean((0, 1)).tolist(), auc={k: [a(v, Y, l) for l in range(4)] for k, v in S.items()}, versus={}, calibration={k: calibration(v[..., :3].ravel(), Y[..., :3].ravel())[0] for k, v in S.items() if v.min() >= 0 and v.max() <= 1})
    for k, v in res['auc'].items(): print(f'{k:46s}' + ''.join(f'{x:8.3f}' for x in v[:3]) + f'{v[3]:11.3f}')
    print(f'\n{NET}, one minute, minus:')
    for k in S:
        if k != NET: d = [a(S[NET][i], Y[i], 0) - a(S[k][i], Y[i], 0) for i in draws]; q = res['versus'][k] = [res['auc'][NET][0] - res['auc'][k][0], *map(float, np.percentile(d, [2.5, 97.5]))]; print(f'  {k:44s}{q[0]:+.3f} [{q[1]:+.3f}, {q[2]:+.3f}]')
    ok = lambda *k: all(res['versus'][x][1] > 0 for x in k); res['marks'] = dict(beats_both_rules=ok(IDLE, POOR), beats_prices_only=ok(OLD), beats_simple_models=ok(LIN, TREE)); print('\nPass marks: ' + ', '.join(f"{k.replace('_', ' ')}: {'PASS' if v else 'FAIL'}" for k, v in res['marks'].items()))
    print('Average gap between stated and true chance: ' + ', '.join(f'{k} {100 * v:.0f} points' for k, v in res['calibration'].items()))
    if path: json.dump(res, open(path, 'w'), indent=1)
    return res


def scores(C, nets, small): lin, tree = simple(small, C); return {**C['rules'], OLD: run(nets[0], C, False), LIN: lin, TREE: tree, NET: run(nets[1], C, True)}


if __name__ == '__main__':
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
    if sys.argv[1] == 'train':
        P, M = bitfinex_money(sys.argv[2]); C = clues(P, M, step=200); print(len(C['Y']), 'windows', flush=True); np.savez_compressed(os.path.join(RES, 'activity-simple.npz'), **fit_simple(C))
        for name, use in (('prices', False), ('activity', True)):
            net = fit(load(os.path.join(RES, 'activity-start.pt')), C, use); torch.save(dict(state=net.state_dict(), cfg=net.cfg, windows=len(C['Y'])), os.path.join(RES, f'linkpfn-{name}.pt')); print('saved', name, flush=True)
    else:
        P, M = binance(sys.argv[2], money=True); C = clues(P, M); s = C['D']['start']; day = lambda t: str(pd.to_datetime(t, unit='ms').date()); nets = [load(os.path.join(RES, f'linkpfn-{k}.pt')) for k in ('prices', 'activity')]
        exam(C, scores(C, nets, np.load(os.path.join(RES, 'activity-simple.npz'))), os.path.join(RES, f"activity_{sys.argv[2].replace(':', '_')}.json"), f'{day(s[0])} to {day(s[-1])}, ')
