"""PCMCI with partial correlation (Runge et al. 2019) on the same markets. Slow, so 200 markets. Needs: pip install tigramite"""
import json, os, sys, time, contextlib, io, warnings; warnings.filterwarnings("ignore")
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from tigramite import data_processing as pp; from tigramite.pcmci import PCMCI; from tigramite.independence_tests.parcorr import ParCorr
from linkpfn.sim import markets; from linkpfn.load import load; from linkpfn.baselines import names; from linkpfn.score import hit, auc
N, T, B = 6, 1000, 200; R, L = markets(B, N, T, (1 << 53)); net = load(); p, t = net.probs(torch.from_numpy(R)); base = names(t, torch.from_numpy(R)); S = np.zeros((B, N, N, 3)); t0 = time.time()
for b in range(B):
    with contextlib.redirect_stdout(io.StringIO()): r = PCMCI(dataframe=pp.DataFrame(R[b].T.astype(float)), cond_ind_test=ParCorr(significance='analytic'), verbosity=0).run_pcmci(tau_min=1, tau_max=3, pc_alpha=None)
    S[b] = (-np.log10(np.maximum(r['p_matrix'][..., 1:4], 1e-300)) + 1e-6 * np.abs(r['val_matrix'][..., 1:4])).transpose(1, 0, 2)      # p_matrix[source, target, lag]
sec = (time.time() - t0) / B; off = ~np.eye(N, dtype=bool); y = L[:, off][..., :3].ravel(); res = {k: dict(hit=hit(v.numpy()[:, off][..., :3].ravel(), y), auc=auc(v.numpy()[:, off][..., :3].ravel(), y)) for k, v in {**base, 'network': p}.items()}; res['PCMCI'] = dict(hit=hit(S[:, off].ravel(), y), auc=auc(S[:, off].ravel(), y), seconds=sec)
for k, v in res.items(): print(f"{k:42s} hit {v['hit']:.3f} auc {v['auc']:.3f}")
json.dump(res, open('results/pcmci.json', 'w'), indent=1)
