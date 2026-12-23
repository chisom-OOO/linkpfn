"""Main table: held-out simulated markets of different sizes and window lengths, with every standard test alongside."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from linkpfn.sim import markets
from linkpfn.load import load
from linkpfn.baselines import names
from linkpfn.score import hit, auc, calibration
net = load(sys.argv[1] if len(sys.argv) > 1 else None); STD = ['cross-correlation / single regression', 'joint regression (VAR)', 'Granger / Engle-Granger']; out = {}
def collect(N, T, B, reps, seed, **kw):
    S = {}; Y = []; F = []
    for r in range(reps):
        R, L = markets(B, N, T, (1 << 50) + seed * 1000 + r, **kw); R = torch.from_numpy(R); off = ~torch.eye(N).bool(); p, t = net.probs(R); base = names(t, R); base['network'] = p
        for k, v in base.items(): S.setdefault(k, []).append(v[:, off].numpy())
        Y.append(L[:, off.numpy()]); F.append(np.full(len(R), r))
    return {k: np.concatenate(v) for k, v in S.items()}, np.concatenate(Y), np.concatenate(F)
def report(tag, N, T, B, reps, seed, **kw):
    S, Y, F = collect(N, T, B, reps, seed, **kw); r = dict(N=N, T=T, markets=len(Y)); e, rows = calibration(S['network'].ravel(), Y.ravel()); r['calibration'] = e; r['bins'] = rows; line = f'{tag:34s} N={N:2d} T={T:4d} cal {e:.3f}'
    for nm, s in (('lead-lag', slice(0, 3)), ('pull-back', slice(3, 4))):
        h = {k: hit(v[..., s].ravel(), Y[..., s].ravel()) for k, v in S.items()}; a = {k: auc(v[..., s].ravel(), Y[..., s].ravel()) for k, v in S.items()}; best = max(STD, key=h.get)
        d = [hit(S['network'][F == f][..., s].ravel(), Y[F == f][..., s].ravel()) - hit(S[best][F == f][..., s].ravel(), Y[F == f][..., s].ravel()) for f in np.unique(F)]
        e_ = {k: float(np.std([hit(v[F == f][..., s].ravel(), Y[F == f][..., s].ravel()) for f in np.unique(F)], ddof=1) / len(np.unique(F)) ** .5) for k, v in S.items()}
        r[nm] = dict(hit_se=e_, hit=h, auc=a, best=best, gain=h['network'] - h[best], se=float(np.std(d, ddof=1) / len(d) ** .5)); line += f" | {nm}: {h['network']:.3f} vs {h[best]:.3f} ({h['network'] - h[best]:+.3f} +-{r[nm]['se']:.3f}) auc {a['network']:.3f} vs {a[best]:.3f}"
    out[tag] = r; print(line, flush=True)
if __name__ == '__main__':
    for i, (N, T) in enumerate([(3, 1000), (6, 1000), (12, 1000), (6, 250), (6, 500), (6, 2000)]): report(f'market-style {N}x{T}', N, T, 100 if N < 12 else 40, 10, i)
    report('clean, steady links', 6, 1000, 100, 10, 20, clean=True, drift=False); report('very fat tails (df 2.3, unseen)', 6, 1000, 100, 10, 21, tails=2.3); report('heavy bounce (1.2 sd, unseen)', 6, 1000, 100, 10, 22, noise=1.2); report('15 assets (unseen size)', 15, 1000, 30, 10, 23)
    # markets with no links at all: how many does each method claim at its usual setting?
    R, L = markets(400, 6, 1000, 1 << 51, null=True); R = torch.from_numpy(R); off = ~torch.eye(6).bool(); p, t = net.probs(R); b = names(t, R); n = p[:, off].numel() / 400
    from scipy.stats import norm
    def bh(z, q=.05):
        pv = 2 * norm.sf(z.reshape(len(z), -1)); o = np.sort(pv, 1); m = pv.shape[1]; ok = o <= q * np.arange(1, m + 1) / m; return np.where(ok.any(1), m - ok[:, ::-1].argmax(1), 0).mean()
    out['null'] = dict(network50=float((p[:, off] > .5).float().sum() / 400), network80=float((p[:, off] > .8).float().sum() / 400), var_bh=float(bh(b['joint regression (VAR)'][:, off][..., :3].numpy())), granger_bh=float(bh(b['Granger / Engle-Granger'][:, off][..., :3].numpy())), candidates=n)
    print('no-link markets, false links per market:', out['null']); json.dump(out, open('results/simulated.json', 'w'), indent=1, default=float)
