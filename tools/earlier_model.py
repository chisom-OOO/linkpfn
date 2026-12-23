"""Causal Pretraining (Stein et al. 2024) with its own published weights, on our markets at the shape it was trained for: 5 series, 600 steps, lag up to 3.
python tools/earlier_model.py PATH_TO_CausalPretraining"""
import json, os, sys, collections, typing
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); from linkpfn.sim import markets; from linkpfn.load import load; from linkpfn.baselines import names; from linkpfn.score import hit, auc
cp = os.path.abspath(sys.argv[1]); sys.path.insert(0, cp); from model.model_wrapper import Architecture_PL; from helpers.tools import lagged_batch_corr
import omegaconf
torch.serialization.add_safe_globals([dict, list, int, collections.defaultdict, typing.Any, omegaconf.nodes.AnyNode, omegaconf.listconfig.ListConfig, omegaconf.base.ContainerMetadata, omegaconf.base.Metadata])   # plain settings only; nothing in the file runs
N, T, B = 5, 600, 20; net = load(); off = ~np.eye(N, dtype=bool); S = {}; Y = []; nets = {}
for f in ['mlp', 'unidirectional', 'bidirectional', 'convMixer', 'transformer']:
    k = torch.load(f'{cp}/pretrained_weights/{f}.ckpt', map_location='cpu', weights_only=True); m = Architecture_PL(**{a: (list(b) if isinstance(b, omegaconf.ListConfig) else b) for a, b in k['hyper_parameters'].items()}); m.load_state_dict(k['state_dict']); nets[f] = m.model.eval()
for r in range(50):
    R, L = markets(B, N, T, (1 << 52) + r); R = torch.from_numpy(R); p, t = net.probs(R); b = names(t, R); b['linkpfn'] = p; X = R.transpose(1, 2)
    with torch.no_grad():
        for scale in ('minmax', 'zscore'):                   # they train on both scalings; keep whichever suits each network better
            Q = (X - X.amin((1, 2), True)) / (X.amax((1, 2), True) - X.amin((1, 2), True)) if scale == 'minmax' else (X - X.mean(1, True)) / X.std(1, keepdim=True)
            for f, m in nets.items():
                y = m((Q, lagged_batch_corr(Q, 3))); y = y[0] if isinstance(y, tuple) else y; b[f'CP {f} {scale}'] = torch.cat([y.flip(-1), torch.zeros(B, N, N, 1)], -1)
    for k, v in b.items(): S.setdefault(k, []).append(v.numpy()[:, off][..., :3])
    Y.append(L[:, off][..., :3])
y = np.concatenate(Y).ravel(); res = {k: dict(hit=hit(np.concatenate(v).ravel(), y), auc=auc(np.concatenate(v).ravel(), y)) for k, v in S.items()}
for k, v in sorted(res.items(), key=lambda a: -a[1]['auc']): print(f"{k:42s} hit {v['hit']:.3f} auc {v['auc']:.3f}")
json.dump(res, open('results/earlier_model.json', 'w'), indent=1)
