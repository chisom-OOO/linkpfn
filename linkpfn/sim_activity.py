"""The simulator again, with one change of mind: size matters. Every asset has a hidden size. Bigger assets trade more,
update their price more often and tend to lead. Smaller ones trade less, go quiet and tend to follow. How strongly this
holds differs from market to market, and in some it does not hold at all.

The answers changed too. In sim.py a late price that catches up is a trap and never counts as a link. Here a lead-lag
link is real if a joint regression on the next 8,000 printed ticks finds it, the same way real prices are marked."""
import numpy as np
from numba import njit, prange

FUT = 8000
LAGS = 3


@njit(cache=True)
def _loguniform(a, b):
    return np.exp(np.log(a) + (np.log(b) - np.log(a)) * np.random.random())


@njit(cache=True)
def _shape(T, drift):
    """Strength of one link over time: constant, on for a stretch, or fading in and out."""
    s = np.ones(T, np.float32)
    if not drift or np.random.random() < .4:
        return s
    if np.random.random() < .5:
        w = int(T * (.25 + .6 * np.random.random())); a = int((T - w) * np.random.random())
        s[:] = 0; s[a:a + w] = 1
    else:
        ph = 6.2832 * np.random.random(); f = (.5 + 1.5 * np.random.random()) * 6.2832 / T
        for t in range(T):
            s[t] = max(0., .6 + .8 * np.sin(ph + f * t))
    return s


@njit(cache=True)
def _rep(TW, TT, dw):
    s = _shape(TW, dw); o = np.empty(TT, np.float32)
    for t in range(TT): o[t] = s[t % TW]
    return o


@njit(cache=True)
def _market(seed, N, T, clean, tails, noise, drift, null, R, L, V):
    np.random.seed(seed)
    W = 60; TW = T + W; TT = TW + FUT
    u = np.random.random
    load = np.ones(N) + .4 * np.random.normal(0, 1, N); fv = .3 + 1.2 * u() if u() < .8 else 0.
    grp = np.zeros(N); gv = 0.
    if u() < .4:
        gv = .3 + .7 * u()
        for i in range(N): grp[i] = 1. if u() < .5 else 0.
    df = 30. if (clean or u() < .35) else 2.6 + 5 * u()
    if tails > 0: df = tails
    sv = .2 * u() if (not clean and u() < .5) else 0.
    # links
    A = np.zeros((N, N, LAGS)); idA = -np.ones((N, N, LAGS), np.int64)
    shapes = []; dw = drift and u() < .5; kind = u()
    size_ = np.random.normal(0, 1, N); size_ -= size_.mean(); pull_ = 0. if u() < .15 else 3 * u()      # each asset's size, and how much size decides who leads
    sg = lambda x: 1 / (1 + np.exp(-x))
    if kind < .75:                                                        # scattered links, from almost none to dense
        k = 2.2 * u() / N / LAGS if u() < .7 else .1 + .3 * u()
        cap = .35 if k < .1 else .15
        for j in range(N):
            for i in range(N):
                for l in range(LAGS):
                    if i != j and u() < 2 * k * sg(pull_ * (size_[i] - size_[j])): A[j, i, l] = _loguniform(.03, cap) * (1 if u() < .5 else -1)
    if kind > .55 and N > 1:                                              # a leader that most others follow, fading over the next ticks
        for h in range(1 + int(u() < .3)):
            i = int(np.argmax(pull_ * size_ - np.log(-np.log(np.random.random(N))))); share = .4 + .6 * u(); decay = .6 * u(); size = _loguniform(.05, .35)
            for j in range(N):
                if i != j and u() < share:
                    c = size * (.4 + 1.2 * u())
                    for l in range(LAGS): A[j, i, l] += c; c *= decay
    if kind > .8:                                                         # slow assets that catch up with the whole market
        decay = .6 * u(); size = _loguniform(.1, .5)
        for j in range(N):
            if u() < sg(-pull_ * size_[j]):
                c = size * (.4 + 1.2 * u()) / (N - 1)
                for l in range(LAGS):
                    for i in range(N):
                        if i != j: A[j, i, l] += c
                    c *= decay
    for j in range(N):                                                    # keep the market stable, add some self-reversal, and give each link its own on/off pattern
        t = np.abs(A[j]).sum()
        if t > .8: A[j] *= .8 / t
        if u() < .3: A[j, j, 0] = -.25 * u()
        for i in range(N):
            w = _rep(TW, TT, dw)
            for l in range(LAGS):
                if A[j, i, l] != 0: idA[j, i, l] = len(shapes); shapes.append(w if i != j else np.ones(TT, np.float32))
    K = np.zeros((N, N)); kap = np.zeros((N, N)); idK = -np.ones((N, N), np.int64)   # j is pulled to K-weighted others
    pk = u() / N
    for j in range(N):
        for i in range(N):
            if i != j and u() < pk:
                K[j, i] = .5 + u(); kap[j, i] = _loguniform(.008, .15); idK[j, i] = len(shapes); shapes.append(_rep(TW, TT, dw))
    bk = np.zeros(N); bw = np.zeros((N, N)); bid = -np.ones(N, np.int64)              # some assets are pulled to a basket, or to the market as a whole
    if N >= 3 and u() < .5:
        pj = 1. / N if u() < .4 else .2 + .7 * u(); size = _loguniform(.01, .2)
        for j in range(N):
            if u() < pj:
                m = min(N - 1, 2 + int((N - 2) * u()) if u() < .5 else N - 1); c = 0
                while c < m:
                    i = int(N * u())
                    if i != j and bw[j, i] == 0: bw[j, i] = .5 + u(); c += 1
                bw[j] /= bw[j].sum(); bk[j] = size * (.5 + u()); bid[j] = len(shapes); shapes.append(_rep(TW, TT, dw))
    if null: A[:] = 0; kap[:] = 0; bk[:] = 0
    P = np.zeros((TT, N)); X = np.zeros((TT, N)); lv = 0.; e = np.zeros(N)
    for t in range(3, TT):
        f = np.random.normal(0, 1); g = np.random.normal(0, 1)
        if sv > 0: lv = .985 * lv + sv * np.random.normal(0, 1)
        vol = np.exp(min(1.5, max(-1.5, lv)))
        for j in range(N):
            z = np.random.normal(0, 1)
            if df < 29: z *= np.sqrt((df - 2) / (2 * np.random.gamma(df / 2, 1.)))
            m = 0.
            for i in range(N):
                for l in range(LAGS):
                    if A[j, i, l] != 0: m += A[j, i, l] * shapes[idA[j, i, l]][t] * X[t - 1 - l, i]
                if kap[j, i] > 0: m -= kap[j, i] * shapes[idK[j, i]][t] * (P[t - 1, j] - K[j, i] * P[t - 1, i])
            if bk[j] > 0:
                b = 0.
                for i in range(N): b += bw[j, i] * P[t - 1, i]
                m -= bk[j] * shapes[bid[j]][t] * (P[t - 1, j] - b)
            e[j] = m + vol * (load[j] * fv * f + grp[j] * gv * g + z)
        for j in range(N):
            X[t, j] = max(-25., min(25., e[j])); P[t, j] = P[t - 1, j] + X[t, j]
    # printed prices
    bs = np.zeros(N); gr = np.zeros(N); st = np.zeros(N)
    if not clean:
        a, b, c = u() < .6, u() < .5, u() < .7; big = .05 + .55 * u()
        for j in range(N):
            if a: bs[j] = .8 * u()
            if b: gr[j] = 1.5 * u()
            if c: st[j] = big * sg(-(.5 + pull_) * size_[j] + .5 * np.random.normal(0, 1))
    if noise >= 0: bs[:] = noise
    O = P.copy()
    for j in range(N):
        for t in range(TT):
            O[t, j] = P[t, j] + bs[j] * (1 if u() < .5 else -1)
            if gr[j] > .05: O[t, j] = np.round(O[t, j] / gr[j]) * gr[j]
            if t > 0 and u() < st[j]: O[t, j] = O[t - 1, j]
    for j in range(N):
        for t in range(T): R[j, t] = O[W + t, j] - O[W + t - 1, j]
    # what the outside sees of size: traded money, and the share of minutes with no trade
    sc = .3 + 1.6 * u()
    for j in range(N): V[j, 0] = sc * size_[j] + .35 * np.random.normal(0, 1); V[j, 1] = st[j] * (.2 + .8 * u())
    # answers: a link counts if it moves its target by at least 3% of a normal tick and is on for at least a fifth of what you see
    L[:] = 0
    n = FUT - 4; K = LAGS * N; D = np.empty((n, K)); Y = np.empty((n, N))
    for j in range(N):
        d = np.empty(FUT)
        for t in range(FUT): d[t] = O[TW + t, j] - O[TW + t - 1, j]
        s = d.std() + 1e-9
        for t in range(FUT): d[t] = min(10., max(-10., d[t] / s))
        for t in range(n):
            Y[t, j] = d[t + 3]
            for l in range(LAGS): D[t, l * N + j] = d[t + 2 - l]
    G = D.T @ D; G += np.eye(K) * 1e-6 * n; H = np.linalg.inv(G); w = H @ (D.T @ Y); bar = 5 * np.sqrt(n / 20000.)
    for j in range(N):
        r = Y[:, j] - D @ w[:, j]; s2 = (r * r).sum() / n
        for i in range(N):
            if i == j: continue
            for l in range(LAGS):
                if abs(w[l * N + i, j]) / np.sqrt(s2 * H[l * N + i, l * N + i]) > bar: L[j, i, l] = 1
            if kap[j, i] > 0 and shapes[idK[j, i]][W:TW].mean() >= .2: L[j, i, LAGS] = 1
            if bk[j] > 0 and bw[j, i] > 0 and shapes[bid[j]][W:TW].mean() >= .2: L[j, i, LAGS] = 1


@njit(parallel=True, cache=True)
def _markets(seeds, N, T, clean, tails, noise, drift, null):
    B = len(seeds); V = np.zeros((B, N, 2), np.float32); R = np.zeros((B, N, T), np.float32); L = np.zeros((B, N, N, LAGS + 1), np.float32)
    for b in prange(B): _market(seeds[b], N, T, clean, tails, noise, drift, null, R[b], L[b], V[b])
    return R, L, V


def markets(B, N, T, seed, clean=False, tails=0., noise=-1., drift=True, null=False):
    """Returns (returns B,N,T ; links B,N,N,4). links[b,j,i,l] = 1 if i leads j by l+1 ticks; l=3 means j is pulled back to i."""
    seeds = np.random.SeedSequence(seed).generate_state(B).astype(np.int64)
    return _markets(seeds, N, T, clean, float(tails), float(noise), drift, null)
