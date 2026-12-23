"""Real one-minute crypto closes. Nobody knows the true links here, so each method reads one 1,000-minute window and is marked on what happens afterwards:
  lead-lag   does the link show up in a regression on the NEXT 20,000 minutes (|t| > 5)? The marking test is the standard one, on 20 times the data.
  pull-back  does the same gap, measured from its OLD average, keep closing over the next 1,000 minutes (t < -3)? Centring on the new
             average instead would make random walks look pulled back.
  forecast   keep only the links a method picks, fit by least squares, forecast the next 1,000 minutes.
python tools/real_crypto.py PATH_TO/fromBitFinex [tune|exam]
python tools/real_crypto.py binance 2026-07:2026-11"""
import glob, json, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from linkpfn.load import load; from linkpfn.baselines import names; from linkpfn.score import hit, auc
from linkpfn.model import evidence
W, LONG, N, MINTRADE = 1000, 20000, 6, .8
part = sys.argv[2] if len(sys.argv) > 2 else 'exam'; CUT = pd.Timestamp('2018-07-01').value // 10 ** 6     # 'tune' = before July 2018, 'exam' = after
def bitfinex(root):
    P = pd.DataFrame({d: pd.concat([pd.read_csv(f, sep='\t', usecols=['MTS', 'CLOSE']) for f in glob.glob(f'{root}/{d}/{d}_*_USD.csv')]).drop_duplicates('MTS').set_index('MTS').CLOSE for d in sorted(os.listdir(root))}); return P.reindex(np.arange(P.index.min() // 60000, P.index.max() // 60000 + 1) * 60000)
def binance(span, coins='BTC ETH XRP LTC EOS ADA BNB SOL DOGE LINK AVAX DOT'.split()):
    """Free monthly files from data.binance.vision. A minute with no trades counts as not seen."""
    import io, urllib.error, urllib.request, zipfile
    a, b = span.split(':'); S = {}
    for c in coins:
        x = []
        for m in pd.period_range(a, b, freq='M'):
            f = f'data/{c}USDT-1m-{m}.zip'; os.makedirs('data', exist_ok=True)
            try:
                if not os.path.exists(f): q = urllib.request.urlopen(f'https://data.binance.vision/data/spot/monthly/klines/{c}USDT/1m/{c}USDT-1m-{m}.zip').read(); open(f, 'wb').write(q)
            except urllib.error.HTTPError: print('no file for', c, m); continue
            with zipfile.ZipFile(f) as z: k = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None)
            k = k[pd.to_numeric(k[0], errors='coerce').notna()].astype(float); k[0] = np.where(k[0] > 1e14, k[0] // 1000, k[0]); x.append(k[k[5] > 0].set_index(0)[4])
        if x: S[c] = pd.concat(x); S[c].index = S[c].index.astype('int64'); print(c, len(S[c]), 'minutes', flush=True)
    P = pd.DataFrame(S); return P.reindex(np.arange(P.index.min() // 60000, P.index.max() // 60000 + 1) * 60000)
if sys.argv[1] == 'binance': P = binance(part); part = 'binance'
else:
    pk = os.path.join(sys.argv[1], '..', 'crypto1m.pkl'); P = pd.read_pickle(pk) if os.path.exists(pk) else bitfinex(sys.argv[1]); P.to_pickle(pk)
seen = P.notna().to_numpy(); lp = np.log(P.ffill().to_numpy()); r = np.diff(lp, axis=0, prepend=np.nan); coins = list(P.columns)
def regress(y, X):
    G = X.T @ X; H = np.linalg.inv(G + 1e-8 * np.trace(G) / len(G) * np.eye(len(G))); w = H @ X.T @ y; e = y - X @ w; return w, w / np.sqrt((e @ e) / len(y) * np.diag(H))
def lagged(z): return np.concatenate([z[:, 2:-1], z[:, 1:-2], z[:, :-3]]).T
net = load(); rng = np.random.default_rng(0); Rs, Ls, Lp, when, fut, mask = [], [], [], [], [], []
for s in range(1, len(P) - W - LONG, W):
    if part == 'tune' and P.index[s] + (W + LONG) * 60000 > CUT or part == 'exam' and P.index[s] < CUT: continue
    ok = [c for c in range(len(coins)) if seen[s:s + 2 * W, c].mean() >= MINTRADE and seen[s:s + W + LONG, c].mean() >= .6 * MINTRADE and np.isfinite(r[s:s + W + LONG, c]).all() and seen[s - 1::-1, c][:5000].any()]
    if len(ok) < N: continue
    c = np.sort(rng.choice(ok, N, False)); R = r[s:s + W, c].T; F = r[s + W:s + W + LONG, c].T
    sd = F.std(1, keepdims=True); z = np.clip(F / sd, -10, 10); X = lagged(z); t = np.stack([regress(z[j, 3:], X)[1] for j in range(N)])   # target, lag*N+source
    lab = np.zeros((N, N, 4)); lab[..., :3] = (np.abs(t.reshape(N, 3, N)) > 5).transpose(0, 2, 1)
    p = np.cumsum(R / R.std(1, keepdims=True), 1); f1 = F[:, :W]; q = p[:, -1:] + np.cumsum(f1 / R.std(1, keepdims=True), 1); full = np.concatenate([p, q], 1); m = p.mean(1, keepdims=True)
    for j in range(N):
        for i in range(N):
            if i == j: continue
            b = ((p[j] - m[j]) @ (p[i] - m[i])) / ((p[i] - m[i]) @ (p[i] - m[i])); g = (full[j] - m[j]) - b * (full[i] - m[i]); g = g[W - 1:-1]; y = f1[j] / R[j].std(); w = g @ y / (g @ g); lab[j, i, 3] = w / np.sqrt(((y - w * g) @ (y - w * g)) / W / (g @ g)) < -3
    Rs.append(R / R.std(1, keepdims=True)); Ls.append(lab); fut.append(np.concatenate([R[:, -3:], f1], 1) / R.std(1, keepdims=True)); when.append(P.index[s])
R = torch.tensor(np.stack(Rs), dtype=torch.float32); L = np.stack(Ls); fut = np.stack(fut); M = len(R); print(M, 'windows,', pd.to_datetime(when[0], unit='ms').date(), 'to', pd.to_datetime(when[-1], unit='ms').date(), '| share of links that hold up:', L[:, ~np.eye(N, dtype=bool)].mean((0, 1)).round(3))
p, t = net.probs(R); S = names(t, R); S['network'] = p; off = ~np.eye(N, dtype=bool); S = {k: v.numpy()[:, off] for k, v in S.items()}; Y = L[:, off]; res = dict(windows=M, start=str(pd.to_datetime(when[0], unit='ms').date()), end=str(pd.to_datetime(when[-1], unit='ms').date()), base=Y.mean((0, 1)).tolist())
blocks = np.arange(M) // 20; B = blocks.max() + 1; brng = np.random.default_rng(1); draws = [np.concatenate([np.where(blocks == b)[0] for b in brng.integers(0, B, B)]) for _ in range(300)]
for nm, s in (('lead-lag', slice(0, 3)), ('pull-back', slice(3, 4))):
    A = {k: auc(v[..., s].ravel(), Y[..., s].ravel()) for k, v in S.items()}; H = {k: hit(v[..., s].ravel(), Y[..., s].ravel()) for k, v in S.items()}; res[nm] = {}
    for k in S:
        d = [auc(S['network'][i][..., s].ravel(), Y[i][..., s].ravel()) - auc(S[k][i][..., s].ravel(), Y[i][..., s].ravel()) for i in draws]; lo, hi = np.percentile(d, [2.5, 97.5]); res[nm][k] = dict(auc=A[k], hit=H[k], network_minus=[float(np.mean(d)), float(lo), float(hi)]); print(f"  {nm:9s} {k:40s} auc {A[k]:.3f} hit {H[k]:.3f}  network ahead by {A['network'] - A[k]:+.3f} [{lo:+.3f},{hi:+.3f}]")
# calibration against what held up
pr = S['network']; print('  of links called over 80% likely, share that held up: lead-lag', round(float(Y[..., :3][pr[..., :3] > .8].mean()), 3), 'n', int((pr[..., :3] > .8).sum()), '| pull-back', round(float(Y[..., 3][pr[..., 3] > .8].mean()), 3), 'n', int((pr[..., 3] > .8).sum()))
# forecasting
from sklearn.linear_model import LassoCV
import warnings; warnings.filterwarnings('ignore')
def bh(z, q=.05):
    from scipy.stats import norm
    pv = 2 * norm.sf(np.abs(z)); o = np.argsort(pv); k = np.where(pv[o] <= q * np.arange(1, len(pv) + 1) / len(pv))[0]; m = np.zeros(len(pv), bool); m[o[:k[-1] + 1] if len(k) else []] = True; return m
full = {k: v for k, v in names(t, R).items()}; full['network'] = p; raw = t['raw']['joint'].numpy(); E = {k: np.zeros((M, N)) for k in ('nothing', 'all lags', 'significant (false discovery 5%)', 'lasso', 'network > 50%')}; C = {k: np.zeros((M, N)) for k in E}
for w in range(M):
    z = R[w].numpy().astype(float); X = lagged(z); XF = lagged(fut[w])
    for j in range(N):
        y = z[j, 3:]; yf = fut[w][j, 3:]; own = np.zeros(3 * N, bool); own[[j, N + j, 2 * N + j]] = True; pj = full['network'][w, j, :, :3].numpy().T.ravel()
        picks = {'nothing': np.zeros(3 * N, bool), 'all lags': np.ones(3 * N, bool), 'significant (false discovery 5%)': bh(raw[w, j, :3 * N]) | False, 'network > 50%': (pj > .5) | False}
        for k, m in picks.items():
            f = np.zeros(len(yf))
            if m.any(): f = XF[:, m] @ np.linalg.lstsq(X[:, m], y, rcond=None)[0]
            E[k][w, j] = ((yf - f) ** 2).mean() / (yf ** 2).mean(); C[k][w, j] = m.sum()
        f = XF @ LassoCV(cv=5, alphas=15, fit_intercept=False, max_iter=2000).fit(X, y).coef_; E['lasso'][w, j] = ((yf - f) ** 2).mean() / (yf ** 2).mean()
res['forecast'] = {}
for k, v in E.items():
    d = [100 * (1 - v[i].mean()) for i in draws]; q = [100 * (v[i].mean() - E['network > 50%'][i].mean()) for i in draws]; res['forecast'][k] = dict(r2=100 * (1 - v.mean()), ci=[float(x) for x in np.percentile(d, [2.5, 97.5])], network_minus=[float(np.mean(q)), *map(float, np.percentile(q, [2.5, 97.5]))], links=float(C[k].mean())); print(f"  forecast {k:34s} R2 {100 * (1 - v.mean()):+.2f}%  links per asset {C[k].mean():.1f}  network ahead by {np.mean(q):+.2f} [{np.percentile(q, 2.5):+.2f},{np.percentile(q, 97.5):+.2f}]")
json.dump(res, open('results/crypto_' + part + '.json', 'w'), indent=1)
