"""Turns a window of returns into evidence about every possible link, then into probabilities."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

LAGS, SUB = 3, 8
_cache = {}


def _index(N):
    """Which columns of the big matrix belong to each target asset."""
    if N in _cache: return _cache[N]
    oth = torch.tensor([[i for i in range(N) if i != j] for j in range(N)]).reshape(N, N - 1)
    lag = torch.arange(3 * N).expand(N, -1)
    gap = 4 * N + torch.arange(N)[:, None] * (N - 1) + torch.arange(N - 1)[None]
    bas = 4 * N + N * (N - 1) + torch.arange(N)[:, None]
    _cache[N] = oth, torch.cat([lag, gap, bas], 1), torch.cat([lag, gap], 1), torch.cat([lag, gap, 3 * N + oth], 1)
    return _cache[N]


def _tstats(G, S, y, n, keep):
    """Regression t-statistics of columns S for target column y, from the matrix of products G."""
    B = G.shape[0]; N, K = S.shape; b = torch.arange(B)[:, None, None, None]
    A = G[b, S[None, :, :, None], S[None, :, None, :]] + 1e-3 * torch.eye(K)
    c = G[b[..., 0], S[None], y[None, :, None]]
    I = torch.linalg.inv(A.double()).float(); w = torch.einsum('bnkl,bnl->bnk', I, c)
    s2 = (G[torch.arange(B)[:, None], y[None], y[None]] - (w * c).sum(-1)).clamp(min=1e-3)
    return (w / torch.sqrt(s2[..., None] * I.diagonal(dim1=-2, dim2=-1).clamp(min=1e-9)) * math.sqrt(n))[..., :keep], w[..., :keep]


def evidence(R):
    """R: B,N,T returns. Out: one row of numbers for every (target, source, kind) and the raw tests used as baselines."""
    B, N, T = R.shape                                                          # no centring: it would make a random walk look pulled back
    n = (T - 3) // SUB * SUB; R = R[..., T - n - 3:]; T = n + 3
    Z = R / (R.std(-1, keepdim=True) + 1e-9)
    k = 25; v = F.avg_pool1d(F.pad(Z.abs(), (k, k), mode='replicate'), 2 * k + 1, 1); q = Z / (.8 * v + .2 * Z.abs().mean(-1, keepdim=True) + .05)
    q = q.clamp(-2.5, 2.5); q = q / (q.std(-1, keepdim=True) + 1e-9)       # calm version: local volatility removed, jumps clipped
    P = Z.cumsum(-1)[..., 2:-1]; P = P - P.mean(-1, keepdim=True)              # price just before each row
    C = P @ P.mT / n; d = C.diagonal(dim1=1, dim2=2); oth, S, SJ, SA = _index(N)
    beta = C / (d[:, None, :] + 1e-9)                                          # beta[j,i]: j explained by i
    bo = beta[:, torch.arange(N)[:, None], oth]                                # B,N,N-1
    gap = P[:, :, None] - bo[..., None] * P[:, oth]
    Co = C[:, oth[:, :, None], oth[:, None, :]] + 1e-3 * (d.mean(1)[:, None, None, None]) * torch.eye(N - 1)
    co = C[:, torch.arange(N)[:, None], oth]; bm = torch.linalg.solve(Co.double(), co.double()).float()
    bas = P - (bm[..., None] * P[:, oth]).sum(2)
    gs = gap.std(-1, keepdim=True) + 1e-6; gap = gap / gs; bas = bas / (bas.std(-1, keepdim=True) + 1e-6)
    lev = torch.cat([gap.reshape(B, N * (N - 1), n), bas], 1); y = 3 * N + torch.arange(N); m = 3 * N + N - 1
    out, tests, ac, ba = [], {}, None, []
    for name, V in (('raw', Z), ('calm', q)):
        D = torch.cat([V[..., 2:-1], V[..., 1:-2], V[..., :-3], V[..., 3:], lev], 1)       # lag1, lag2, lag3, now, levels
        Ds = D.reshape(B, -1, SUB, n // SUB).transpose(1, 2); Gs = Ds @ Ds.mT; G = Gs.sum(1) / n
        tj, _ = _tstats(G, SJ, y, n, m); ta, _ = _tstats(G, SA, y, n, m)
        b = torch.arange(B)[:, None, None]; sd = torch.sqrt(G.diagonal(dim1=1, dim2=2) + 1e-9)
        tm = G[b, S[None], y[None, :, None]] / (sd[b, S[None]] * sd[b, y[None, :, None]]) * math.sqrt(n)
        ba.append(tm[..., m] / 3); tm = tm[..., :m]
        sub = Gs[torch.arange(B)[:, None, None, None], torch.arange(SUB), S[None, :, :m, None], y[None, :, None, None]] / math.sqrt(n // SUB)
        out += [tj[..., None], ta[..., None], tm[..., None], sub]
        tests[name] = dict(joint=tj, adjusted=ta, single=tm)
        if name == 'raw':
            j = torch.arange(N)[:, None]; g = S[:, 3 * N:m]; yo = y[oth]; yy = lambda a, c: G[b, a[None], c[None]]
            cv = yy(g, y[:, None].expand(N, N - 1)) - bo * yy(g, yo); vv = yy(y[:, None].expand(N, N - 1), y[:, None].expand(N, N - 1)) + bo ** 2 * yy(yo, yo) - 2 * bo * yy(y[:, None].expand(N, N - 1), yo)
            gg = yy(g, g); w = cv / gg; adf = w / torch.sqrt((vv - w * cv).clamp(min=1e-6) / gg / n); tests['adf'] = adf
            ac = torch.stack([G[:, l * N + torch.arange(N), y] for l in range(3)], -1); Gy = G[:, y][:, :, y]
    e = torch.cat(out, -1)                                                       # B,N,m,feat
    lagp = e[:, :, :3 * N].reshape(B, N, 3, N, -1).permute(0, 1, 3, 2, 4)        # B,target,source,lag,feat
    gapp = torch.zeros(B, N, N, 1, e.shape[-1]); gapp[:, torch.arange(N)[:, None], oth, 0] = e[:, :, 3 * N:]
    e = torch.cat([lagp, gapp], 3)                                               # B,N,N,4,feat
    A = torch.cat([ac, (Z.pow(4).mean(-1, keepdim=True)).log(), (R == R.new_zeros(1)).float().mean(-1, keepdim=True), Z.abs().mean(-1, keepdim=True), torch.stack(ba, -1)], -1)
    pair = torch.zeros(B, N, N, 4); ji = torch.arange(N)[:, None]
    pair[:, ji, oth, 0] = tests['adf'] / 3; pair[:, ji, oth, 1] = (bm * torch.sqrt(d[:, oth] / d[:, :, None])).clamp(-3, 3); pair[..., 2] = Gy; pair[..., 3] = C / torch.sqrt(d[:, :, None] * d[:, None, :])
    return e, A, pair, n, tests


def activity(money):
    """money: B,N,T traded per tick. Out: B,N,2, the log of the total against the group's average, and the share of ticks with no trade."""
    m = torch.as_tensor(money, dtype=torch.float32); v = (m.sum(-1) + 1).log()
    return torch.stack([(v - v.mean(1, keepdim=True)).clamp(-5, 5), (m == 0).float().mean(-1)], -1)


class LinkNet(nn.Module):
    def __init__(s, d=88, layers=2, activity=False):
        super().__init__(); f = 2 * (3 + SUB); s.f = f
        s.inp = nn.Sequential(nn.Linear(2 * f + 16 + 8 + 5 + 2, d), nn.GELU(), nn.Linear(d, d), nn.GELU())
        s.mix = nn.ModuleList([nn.Sequential(nn.LayerNorm(5 * d), nn.Linear(5 * d, d), nn.GELU(), nn.Linear(d, d)) for _ in range(layers)])
        s.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)); s.cfg = dict(d=d, layers=layers)
        if activity:                                                            # also reads how much each asset trades
            s.act = nn.Linear(4, d, bias=False); nn.init.zeros_(s.act.weight); s.cfg['activity'] = True

    def forward(s, e, A, pair, n, V=None):
        B, N, _, K, _ = e.shape; a = torch.asinh(e)
        typ = torch.eye(5)[None, None, None, :4].expand(B, N, N, 4, 5).clone(); typ[:, torch.arange(N), torch.arange(N), :, 4] = 1
        x = torch.cat([a, a.transpose(1, 2), A[:, :, None, None].expand(B, N, N, 4, 8), A[:, None, :, None].expand(B, N, N, 4, 8),
                       pair[:, :, :, None].expand(B, N, N, 4, 4), pair.transpose(1, 2)[:, :, :, None].expand(B, N, N, 4, 4), typ,
                       torch.full((B, N, N, 4, 1), math.log(n) / 7), torch.full((B, N, N, 4, 1), math.log(N) / 3)], -1)
        if V is None: h = s.inp(x)
        else:
            v = torch.cat([V[:, :, None].expand(B, N, N, 2), V[:, None].expand(B, N, N, 2)], -1)[:, :, :, None].expand(B, N, N, 4, 4)
            h = s.inp[1:](s.inp[0](x) + s.act(v))
        for m in s.mix:                                                         # each link looks at its pair, its target, its source and the market
            z = torch.cat([h, h.mean(3, True).expand_as(h), h.amax((2, 3), True).expand_as(h), h.mean((1, 3), True).expand_as(h), h.mean((1, 2, 3), True).expand_as(h)], -1)
            h = h + m(z)
        return s.out(h)[..., 0]                                                  # B,target,source,kind: log-odds

    def probs(s, R, V=None):
        with torch.no_grad(): e, A, p, n, t = evidence(R); return torch.sigmoid(s(e, A, p, n, V)), t
