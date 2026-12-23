"""The kill test, fixed before the first model was trained. It runs on the first prototype's simulator (kill_sim.py), not the one this network trained on.
Pass marks: at 5% false alarms find at least 0.05 more real links than the best standard test, for both kinds; calibration error at most 0.05; no worse under price noise it rarely saw."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); sys.path.insert(0, os.path.dirname(__file__))
from kill_sim import worlds
from linkpfn.load import load
from linkpfn.baselines import names
from linkpfn.score import hit, calibration
net = load(sys.argv[1] if len(sys.argv) > 1 else None)
STD = ['cross-correlation / single regression', 'joint regression (VAR)', 'Granger / Engle-Granger']
def run(B, seeds, **kw):
    H = {0: [], 1: []}; P = []; Y = []
    for s in seeds:
        g = torch.Generator().manual_seed(s); torch.manual_seed(s); N = 3; R, _, L, _ = worlds(B, N, 1010, g, **kw); R = R[..., :1000]
        lab = torch.zeros(B, N, N, 4); lab[..., :3] = L[:, :, :9].reshape(B, N, 3, N).permute(0, 1, 3, 2); oth = torch.tensor([[1, 2], [0, 2], [0, 1]]); lab[:, torch.arange(3)[:, None], oth, 3] = L[:, :, 9:]
        p, t = net.probs(R); base = names(t, R); off = ~torch.eye(N).bool()
        for q, ks in ((0, slice(0, 3)), (1, slice(3, 4))):
            f = lambda a: a[:, off][..., ks].numpy().ravel(); H[q].append({**{b: hit(f(v), f(lab)) for b, v in base.items()}, 'network': hit(f(p), f(lab))})
        P.append(p[:, off].numpy().ravel()); Y.append(lab[:, off].numpy().ravel())
    return H, calibration(np.concatenate(P), np.concatenate(Y))[0]
res = {}; ok = True
for tag, B, seeds, kw in (('main', 200, range(9000, 9010), {}), ('bounce', 100, range(9500, 9510), dict(bounce=1.0))):
    H, cal = run(B, seeds, **kw); res[tag] = dict(calibration=cal); print(f'== {tag}: {B * len(seeds)} markets, 3 assets, 1000 ticks, calibration error {cal:.3f}')
    for q, nm in ((0, 'lead-lag'), (1, 'pull-back')):
        m = {b: float(np.mean([h[b] for h in H[q]])) for b in H[q][0]}; best = max(STD, key=m.get); d = np.array([h['network'] - h[best] for h in H[q]]); r = dict(rates=m, best=best, gain=float(d.mean()), se=float(d.std(ddof=1) / len(d) ** .5)); res[tag][nm] = r
        need = .05 if tag == 'main' else 0.; p = r['gain'] >= need; ok &= p; print(f"  {'PASS' if p else 'FAIL'} {nm}: network {m['network']:.3f}, best standard {m[best]:.3f} ({best}), gain {r['gain']:+.3f} +- {r['se']:.3f}"); print('       ' + ', '.join(f'{b} {v:.3f}' for b, v in m.items()))
ok &= res['main']['calibration'] <= .05; res['pass'] = bool(ok); print('RESULT:', 'PASS' if ok else 'FAIL'); json.dump(res, open('results/kill_test.json', 'w'), indent=1)
