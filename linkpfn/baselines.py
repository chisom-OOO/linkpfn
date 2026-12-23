"""The tests people already use, computed for a whole batch at once. Every score: higher means more link-like."""
import torch


def granger(R):
    """Pairwise Granger t-statistic: does source i at lag l help predict j once j's own three lags are in? B,N,N,3"""
    B, N, T = R.shape; Z = R - R.mean(-1, keepdim=True); y = Z[..., 3:]; X = torch.stack([Z[..., 3 - l:T - l] for l in (1, 2, 3)], 1); n = y.shape[-1]
    out = torch.zeros(B, N, N, 3)
    for j in range(N):
        o = X[:, :, j]; H = torch.linalg.inv((o @ o.mT).double()).float(); pr = lambda v: v - (v @ o.mT @ H) @ o
        yj = pr(y[:, j:j + 1])[:, 0]
        for l in range(3):
            x = pr(X[:, l]); c = (x * yj[:, None]).sum(-1); v = (x * x).sum(-1).clamp(min=1e-9); w = c / v
            out[:, j, :, l] = (w / torch.sqrt((((yj ** 2).sum(-1)[:, None] - c * w).clamp(min=1e-9)) / n / v)).abs()
    return out


def names(tests, R):
    """Dictionary of baseline score arrays, each B,N,N,4 (lead-lag kinds 0-2, pull-back kind 3)."""
    B, N, T = R.shape; oth = torch.tensor([[i for i in range(N) if i != j] for j in range(N)]); J = torch.arange(N)[:, None]
    def grid(t, sign):
        g = torch.zeros(B, N, N, 4); g[..., :3] = t[:, :, :3 * N].reshape(B, N, 3, N).permute(0, 1, 3, 2).abs(); g[:, J, oth, 3] = -t[:, :, 3 * N:4 * N - 1] if sign else t[:, :, 3 * N:4 * N - 1].abs(); return g
    d = {'cross-correlation / single regression': grid(tests['raw']['single'], True), 'joint regression (VAR)': grid(tests['raw']['joint'], True)}
    g = torch.zeros(B, N, N, 4); g[..., :3] = granger(R); g[:, J, oth, 3] = -tests['adf']; d['Granger / Engle-Granger'] = g
    d['ours by hand: calm joint'] = grid(tests['calm']['joint'], True); d['ours by hand: calm + market-adjusted'] = grid(tests['calm']['adjusted'], True); d['market-adjusted joint'] = grid(tests['raw']['adjusted'], True)
    return d
