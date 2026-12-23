"""links = detect(prices)  -  which assets lead, which get pulled back, and how sure we are."""
from collections import namedtuple
import numpy as np
import torch
from .load import load

Link = namedtuple('Link', 'source target kind lag probability')
_net = None


def probabilities(prices, model=None):
    """prices: rows are ticks (oldest first), columns are 3 to 12 assets, 150 to 2,000 rows. Returns target x source x 4: lead-lag at 1, 2, 3 ticks, then pull-back."""
    global _net
    p = np.asarray(prices, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2: raise ValueError('prices must be a table: one row per tick, one column per asset')
    if len(p) < 150: raise ValueError('need at least 150 ticks')
    if not np.isfinite(p).all(): raise ValueError('prices contain gaps; carry the last price forward first')
    if (p > 0).all(): p = np.log(p)
    r = np.diff(p, axis=0).T
    if (r.std(1) == 0).any(): raise ValueError('one asset never moves')
    if model is None: _net = model = _net or load()
    q = model.probs(torch.tensor((r / r.std(1, keepdims=True))[None], dtype=torch.float32))[0][0].numpy().astype(float)
    q[np.arange(len(q)), np.arange(len(q))] = 0
    return q


def detect(prices, names=None, threshold=.5):
    q = probabilities(prices); N = len(q); names = names or list(getattr(prices, 'columns', range(N))); out = []
    for j in range(N):
        for i in range(N):
            for l in range(4):
                if q[j, i, l] > threshold: out.append(Link(names[i], names[j], 'pull-back' if l == 3 else 'lead-lag', None if l == 3 else l + 1, round(float(q[j, i, l]), 3)))
    return sorted(out, key=lambda a: -a.probability)
