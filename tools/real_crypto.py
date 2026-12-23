"""Scores every method on real one-minute crypto prices, marked on what happened afterwards (see real_data.py).
python tools/real_crypto.py PATH_TO/fromBitFinex [tune|exam]     tune = before July 2018, exam = after
python tools/real_crypto.py binance 2025-01:2026-11"""
import json, os, sys, warnings
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, os.path.dirname(__file__)); warnings.filterwarnings('ignore')
from real_data import bitfinex, binance, windows, lagged, CUT, N
from linkpfn.load import load; from linkpfn.baselines import names; from linkpfn.score import hit, auc, calibration
part = sys.argv[2] if len(sys.argv) > 2 else 'exam'
if sys.argv[1] == 'binance': D = windows(binance(part), past=True); part = 'binance'
else: D = windows(bitfinex(sys.argv[1]), start=None if part == 'tune' else CUT, stop=CUT if part == 'tune' else None, past=True)
R = torch.tensor(D['R']); M = len(R); off = ~np.eye(N, dtype=bool); Y = D['L'][:, off]; day = lambda t: str(pd.to_datetime(t, unit='ms').date()); print(f"{M} windows, {day(D['start'][0])} to {day(D['start'][-1])} | share of candidates that are real: lag 1 {Y[..., 0].mean():.3f}, lag 2 {Y[..., 1].mean():.3f}, lag 3 {Y[..., 2].mean():.3f}, pull-back {Y[..., 3].mean():.3f}", flush=True)
G, ONE, VAR, CALM = 'Granger / Engle-Granger', 'cross-correlation / single regression', 'joint regression (VAR)', 'ours by hand: calm joint'
nets = {'LinkPFN, simulator only': load(), 'LinkPFN, then real prices': load(os.path.join(os.path.dirname(__file__), '..', 'results', 'linkpfn-real.pt')), 'control: real prices only': load(os.path.join(os.path.dirname(__file__), '..', 'results', 'control-scratch.pt'))}
S = {}
for a in range(0, M, 100):
    for i, (k, net) in enumerate(nets.items()):
        p, t = net.probs(R[a:a + 100]); S.setdefault(k, []).append(p)
        if i == 0:
            q = names(t, R[a:a + 100])
            for b in (G, ONE, VAR, CALM): S.setdefault(b, []).append(q[b])
S = {k: torch.cat(v).numpy()[:, off].astype(np.float64) for k, v in S.items()}; sm = {int(k): v for k, v in json.load(open(os.path.join(os.path.dirname(__file__), '..', 'results', 'small_models.json'))).items()}; sig = lambda x: 1 / (1 + np.exp(-x))
S['Granger + how common each lag is'] = np.stack([sig(sm[l]['granger'][0] + sm[l]['granger'][1] * np.arcsinh(S[G if l < 3 else ONE][..., l])) for l in range(4)], -1)
idle = (D['R'] == 0).mean(-1); gap = (idle[:, :, None] - idle[:, None, :])[:, off]; I3 = [gap, np.broadcast_to(idle[:, :, None], (M, N, N))[:, off], np.broadcast_to(idle[:, None, :], (M, N, N))[:, off]]
def stacked(l): X = np.stack([np.log(np.clip(S['LinkPFN, simulator only'][..., l], 1e-7, 1 - 1e-7) / (1 - np.clip(S['LinkPFN, simulator only'][..., l], 1e-7, 1 - 1e-7))), *[np.arcsinh(S[b][..., l]) for b in (G, ONE, VAR, CALM)], *I3], -1); return sig(sm[l]['stack'][0] + ((X - sm[l]['mu']) / sm[l]['sd']) @ np.array(sm[l]['stack'][1:]))
S['every test + how often each moves, fitted'] = np.stack([stacked(l) for l in range(4)], -1); S['rule: the one that moves less often follows'] = np.repeat(gap[..., None], 4, -1); past = D['past'][:, off]; ok = np.isfinite(past).all((1, 2)); del S[CALM]
order = ['rule: the one that moves less often follows', ONE, VAR, G, 'Granger + how common each lag is', 'LinkPFN, simulator only', 'every test + how often each moves, fitted', 'control: real prices only', 'LinkPFN, then real prices']
blocks = np.arange(M) // 20; nb = blocks.max() + 1; rng = np.random.default_rng(1); draws = [np.concatenate([np.where(blocks == b)[0] for b in rng.integers(0, nb, nb)]) for _ in range(300)]
sc = {'lags 1-3': lambda s, y: auc(s[..., :3].ravel(), y[..., :3].ravel()), 'lag 1': lambda s, y: auc(s[..., 0].ravel(), y[..., 0].ravel()), 'lag 2': lambda s, y: auc(s[..., 1].ravel(), y[..., 1].ravel()), 'pull-back': lambda s, y: auc(s[..., 3].ravel(), y[..., 3].ravel())}
found = {'lag 1': lambda s, y: hit(s[..., 0].ravel(), y[..., 0].ravel()), 'pull-back': lambda s, y: hit(s[..., 3].ravel(), y[..., 3].ravel())}
def ci(f, a, b): d = [f(S[a][i], Y[i]) - f(S[b][i], Y[i]) for i in draws]; return [float(f(S[a], Y) - f(S[b], Y)), *map(float, np.percentile(d, [2.5, 97.5]))]
res = dict(windows=M, start=day(D['start'][0]), end=day(D['start'][-1]), share=Y.mean((0, 1)).tolist(), methods={}, versus={}, over80={}, forecast={})
print(f"\n{'AUC (0.5 = guessing)':45s}" + ''.join(f'{k:>10s}' for k in sc) + '   found at 5% false alarms: lag 1, pull-back')
for k in order: v = {q: f(S[k], Y) for q, f in sc.items()}; h = {q: f(S[k], Y) for q, f in found.items()}; res['methods'][k] = dict(auc=v, found=h); print(f'{k:45s}' + ''.join(f'{x:10.3f}' for x in v.values()) + f"{h['lag 1']:16.3f}{h['pull-back']:10.3f}")
if ok.sum() > 40: v = [auc(past[ok][..., l].ravel(), Y[ok][..., l].ravel()) for l in (0, 1)]; res['long_history'] = dict(windows=int(ok.sum()), lag1=v[0], lag2=v[1], network_lag1=auc(S[order[-1]][ok][..., 0].ravel(), Y[ok][..., 0].ravel())); print(f"{'(joint regression on 20x the history)':45s}{'':10s}{v[0]:10.3f}{v[1]:10.3f}   on {ok.sum()} windows")
print('\nLinkPFN, then real prices, minus:                  lag 1                     lag 2                     pull-back')
for b in ('rule: the one that moves less often follows', G, ONE, 'every test + how often each moves, fitted', 'control: real prices only', 'LinkPFN, simulator only'):
    c = {q: ci(sc[q], order[-1], b) for q in ('lag 1', 'lag 2', 'pull-back')}; res['versus'][b] = c; print(f'  {b:45s}' + '   '.join(f'{x:+.3f} [{lo:+.3f},{hi:+.3f}]' for x, lo, hi in c.values()))
print('\nof links called over 80% / over 50% likely, share that held up')
for k in list(nets) + ['every test + how often each moves, fitted']:
    q = {}
    for nm, s in (('lead-lag', slice(0, 3)), ('pull-back', slice(3, 4))):
        for c in (.8, .5): m = S[k][..., s] > c; q[f'{nm} {c}'] = [float(Y[..., s][m].mean()) if m.any() else None, int(m.sum())]
        q[f'{nm} calibration'] = calibration(S[k][..., s].ravel(), Y[..., s].ravel())[0]
    res['over80'][k] = q; g = lambda z: f"{100 * z[0]:.0f}% of {z[1]}" if z[1] else 'none'; print(f"  {k:45s} lead-lag {g(q['lead-lag 0.8'])} / {g(q['lead-lag 0.5'])}, error {q['lead-lag calibration']:.3f} | pull-back {g(q['pull-back 0.8'])} / {g(q['pull-back 0.5'])}, error {q['pull-back calibration']:.3f}")
from sklearn.linear_model import LassoCV; from scipy.stats import norm
joint = S[VAR]; E = {k: np.zeros((M, N)) for k in ('all lags', 'significant (false discovery 5%)', 'lasso', *nets)}; col = [[i for i in range(N) if i != j] for j in range(N)]
for w in range(M):
    X = lagged(D['R'][w].astype(float)); XF = lagged(D['future'][w].astype(float))
    for j in range(N):
        y = D['R'][w][j, 3:].astype(float); yf = D['future'][w][j, 3:].astype(float); mse = lambda f: ((yf - f) ** 2).mean() / (yf ** 2).mean(); row = slice(j * (N - 1), (j + 1) * (N - 1))
        def use(m): c = [l * N + col[j][i] for i in range(N - 1) for l in range(3) if m[i, l]]; return mse(XF[:, c] @ np.linalg.lstsq(X[:, c], y, rcond=None)[0]) if c else 1.
        E['all lags'][w, j] = use(np.ones((N - 1, 3), bool)); pv = 2 * norm.sf(joint[w, row, :3]).ravel(); o = np.argsort(pv); k = np.where(pv[o] <= .05 * np.arange(1, 16) / 15)[0]; m = np.zeros(15, bool); m[o[:k[-1] + 1] if len(k) else []] = True; E['significant (false discovery 5%)'][w, j] = use(m.reshape(N - 1, 3))
        for q in nets: E[q][w, j] = use(S[q][w, row, :3] > .5)
        E['lasso'][w, j] = mse(XF @ LassoCV(cv=5, alphas=15, fit_intercept=False, max_iter=2000).fit(X, y).coef_)
print("\nforecast of the next 1,000 minutes from the links each method keeps (R2, 95% interval)")
for k, v in E.items(): d = [100 * (1 - v[i].mean()) for i in draws]; res['forecast'][k] = [float(100 * (1 - v.mean())), *map(float, np.percentile(d, [2.5, 97.5]))]; print(f"  {k:45s} {res['forecast'][k][0]:+.2f}% [{res['forecast'][k][1]:+.2f},{res['forecast'][k][2]:+.2f}]")
json.dump(res, open(os.path.join(os.path.dirname(__file__), '..', 'results', f'real_{part}.json'), 'w'), indent=1)
