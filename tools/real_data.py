"""Real one-minute prices, cut into windows, with answers taken from what happened afterwards ("hindsight").
  lead-lag   real if a joint regression on the NEXT 20,000 minutes gives |t| > 5
  pull-back  real if the same gap, measured from its OLD average, keeps closing over the next 1,000 minutes (t < -3)"""
import glob, io, os, urllib.error, urllib.request, zipfile
import numpy as np, pandas as pd

W, LONG, N, MINTRADE = 1000, 20000, 6, .8
CUT = pd.Timestamp('2018-07-01').value // 10 ** 6
fill = lambda P: P.reindex(np.arange(P.index.min() // 60000, P.index.max() // 60000 + 1) * 60000)


def bitfinex(root):
    pk = os.path.join(root, '..', 'crypto1m.pkl')
    if not os.path.exists(pk): fill(pd.DataFrame({d: pd.concat([pd.read_csv(f, sep='\t', usecols=['MTS', 'CLOSE']) for f in glob.glob(f'{root}/{d}/{d}_*_USD.csv')]).drop_duplicates('MTS').set_index('MTS').CLOSE for d in sorted(os.listdir(root))})).to_pickle(pk)
    return pd.read_pickle(pk)


def binance(span, money=False, coins='BTC ETH XRP LTC EOS ADA BNB SOL DOGE LINK AVAX DOT'.split()):
    """Free monthly files from data.binance.vision, kept in data/. A minute with no trades counts as not seen."""
    a, b = span.split(':'); S = {}; M = {}; os.makedirs('data', exist_ok=True)
    for c in coins:
        x = []
        for m in pd.period_range(a, b, freq='M'):
            f = f'data/{c}USDT-1m-{m}.zip'
            try:
                if not os.path.exists(f): q = urllib.request.urlopen(f'https://data.binance.vision/data/spot/monthly/klines/{c}USDT/1m/{c}USDT-1m-{m}.zip').read(); open(f, 'wb').write(q)
            except urllib.error.HTTPError: continue
            with zipfile.ZipFile(f) as z: k = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), header=None)
            k = k[pd.to_numeric(k[0], errors='coerce').notna()].astype(float); k[0] = np.where(k[0] > 1e14, k[0] // 1000, k[0]); x.append(k[k[5] > 0].set_index(0)[[4, 7]])
        if x: k = pd.concat(x); k.index = k.index.astype('int64'); S[c], M[c] = k[4], k[7]; print(c, len(S[c]), 'minutes', flush=True)
    return (fill(pd.DataFrame(S)), fill(pd.DataFrame(M)).fillna(0.)) if money else fill(pd.DataFrame(S))


def bitfinex_money(root):
    """Dollars traded per minute, on the same grid as bitfinex()."""
    P = bitfinex(root); d = {c: pd.concat([pd.read_csv(f, sep='\t', usecols=['MTS', 'CLOSE', 'VOLUME']) for f in glob.glob(f'{root}/{c}/{c}_*_USD.csv')]).drop_duplicates('MTS').set_index('MTS') for c in P.columns}
    return P, pd.DataFrame({c: x.CLOSE * x.VOLUME for c, x in d.items()}).reindex(P.index).fillna(0.)


def traded(M, D):
    """Money traded in each window of D: windows, coins, minutes."""
    m = M.to_numpy(); return np.stack([m[s:s + W][:, c].T for s, c in zip(D['at'], D['coins'])])


def regress(y, X):
    G = X.T @ X; H = np.linalg.inv(G + 1e-8 * np.trace(G) / len(G) * np.eye(len(G))); w = H @ X.T @ y; e = y - X @ w; return w, w / np.sqrt((e @ e) / len(y) * np.diag(H))


def lagged(z): return np.concatenate([z[:, 2:-1], z[:, 1:-2], z[:, :-3]]).T


def long_test(F):
    """|t| of every lead-lag candidate in a joint regression on a long stretch: target, source, lag."""
    z = np.clip(F / F.std(1, keepdims=True), -10, 10); X = lagged(z); n = len(F); return np.abs(np.stack([regress(z[j, 3:], X)[1] for j in range(n)]).reshape(n, 3, n)).transpose(0, 2, 1)


def answers(R, F):
    L = np.zeros((N, N, 4), np.float32); L[..., :3] = long_test(F) > 5; sd = R.std(1, keepdims=True); p = np.cumsum(R / sd, 1); f1 = F[:, :W] / sd; full = np.concatenate([p, p[:, -1:] + np.cumsum(f1, 1)], 1); m = p.mean(1, keepdims=True)
    for j in range(N):
        for i in range(N):
            if i == j: continue
            b = ((p[j] - m[j]) @ (p[i] - m[i])) / ((p[i] - m[i]) @ (p[i] - m[i])); g = ((full[j] - m[j]) - b * (full[i] - m[i]))[W - 1:-1]; y = f1[j]; w = g @ y / (g @ g); L[j, i, 3] = w / np.sqrt(((y - w * g) @ (y - w * g)) / W / (g @ g)) < -3
    return L


def windows(P, step=W, start=None, stop=None, seed=0, past=False):
    """Every `step` minutes: six randomly drawn coins that trade in at least 80% of minutes. `past` also runs the long test on the 20,000 minutes BEFORE the window ends."""
    seen = P.notna().to_numpy(); r = np.diff(np.log(P.ffill().to_numpy()), axis=0, prepend=np.nan); idx = P.index.to_numpy(); rng = np.random.default_rng(seed); out = dict(start=[], R=[], L=[], future=[], past=[], coins=[], at=[]); c1 = np.vstack([np.zeros(seen.shape[1]), np.cumsum(seen, 0)]); c2 = np.vstack([np.zeros(seen.shape[1]), np.cumsum(~np.isfinite(r), 0)])
    for s in range(1, len(P) - W - LONG, step):
        if start and idx[s] < start or stop and idx[s] + (W + LONG) * 60000 > stop: continue
        ok = [c for c in range(seen.shape[1]) if (c1[s + 2 * W] - c1[s])[c] / (2 * W) >= MINTRADE and (c1[s + W + LONG] - c1[s])[c] / (W + LONG) >= .6 * MINTRADE and c2[s + W + LONG][c] == c2[s][c] and seen[max(0, s - 5000):s, c].any()]
        if len(ok) < N: continue
        c = np.sort(rng.choice(ok, N, False)); R = r[s:s + W, c].T; F = r[s + W:s + W + LONG, c].T
        if past:
            a = s + W - LONG; good = a > 0 and (c2[s + W] - c2[a])[c].max() == 0 and ((c1[s + W] - c1[a])[c] / LONG).min() >= .6 * MINTRADE; out['past'].append(long_test(r[a:s + W, c].T) if good else np.full((N, N, 3), np.nan))
        out['start'].append(idx[s]); out['coins'].append(c); out['at'].append(s); out['L'].append(answers(R, F)); sd = R.std(1, keepdims=True); out['R'].append((R / sd).astype(np.float32)); out['future'].append((np.concatenate([R[:, -3:], F[:, :W]], 1) / sd).astype(np.float32))
    return {k: np.array(v) for k, v in out.items()}
