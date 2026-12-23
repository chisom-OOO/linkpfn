// LinkPFN in plain JavaScript: the same evidence and network as linkpfn/model.py. Checked against it in tests/.
(function (root) {
  const LAGS = 3, SUB = 8;
  const erf = x => { const s = x < 0 ? -1 : 1; x = Math.abs(x); const t = 1 / (1 + .3275911 * x); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x)); };
  const gelu = x => .5 * x * (1 + erf(x / Math.SQRT2));
  function std(a) { let m = 0; for (const v of a) m += v; m /= a.length; let s = 0; for (const v of a) s += (v - m) ** 2; return Math.sqrt(s / (a.length - 1)); }
  function inverse(A) {                                   // Gauss-Jordan with pivoting
    const n = A.length, M = A.map((r, i) => { const q = new Float64Array(2 * n); q.set(r); q[n + i] = 1; return q; });
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(M[r][c]) > Math.abs(M[p][c])) p = r;
      [M[c], M[p]] = [M[p], M[c]]; const d = 1 / M[c][c]; for (let k = c; k < 2 * n; k++) M[c][k] *= d;
      for (let r = 0; r < n; r++) if (r !== c && M[r][c] !== 0) { const f = M[r][c]; for (let k = c; k < 2 * n; k++) M[r][k] -= f * M[c][k]; }
    }
    return M.map(r => r.slice(n));
  }
  function tstats(G, S, y, n, keep) {
    const K = S.length, A = S.map((a, i) => Float64Array.from(S, (b, k) => G[a][b] + (i === k ? 1e-3 : 0))), I = inverse(A), c = S.map(a => G[a][y]);
    const w = I.map(r => r.reduce((q, v, k) => q + v * c[k], 0)); let s2 = G[y][y]; for (let k = 0; k < K; k++) s2 -= w[k] * c[k]; s2 = Math.max(s2, 1e-3);
    return w.slice(0, keep).map((v, k) => v / Math.sqrt(s2 * Math.max(I[k][k], 1e-9)) * Math.sqrt(n));
  }
  function evidence(R0) {
    const N = R0.length; let T = R0[0].length; const n = Math.floor((T - 3) / SUB) * SUB, R = R0.map(r => r.slice(T - n - 3)); T = n + 3;
    const Z = R.map(r => { const s = std(r) + 1e-9; return Float64Array.from(r, v => v / s); }), k = 25;
    const q = Z.map(z => {
      const at = t => Math.abs(z[Math.max(0, Math.min(T - 1, t))]); let s = 0, m = 0; for (let t = -k; t <= k; t++) s += at(t); for (const v of z) m += Math.abs(v); m /= T;
      const o = new Float64Array(T); for (let t = 0; t < T; t++) { o[t] = Math.max(-2.5, Math.min(2.5, z[t] / (.8 * s / (2 * k + 1) + .2 * m + .05))); s += at(t + k + 1) - at(t - k); }
      const d = std(o) + 1e-9; return o.map(v => v / d);
    });
    const P = Z.map(z => { let c = 0, m = 0; const o = new Float64Array(n); for (let t = 0; t < T; t++) { c += z[t]; if (t >= 2 && t < T - 1) { o[t - 2] = c; m += c; } } m /= n; return o.map(v => v - m); });
    const dot = (a, b, s = 0, e = a.length) => { let r = 0; for (let t = s; t < e; t++) r += a[t] * b[t]; return r; };
    const C = P.map(a => P.map(b => dot(a, b) / n)), oth = P.map((_, j) => [...Array(N).keys()].filter(i => i !== j)), beta = C.map(r => r.map((v, i) => v / (C[i][i] + 1e-9)));
    const gaps = [], bas = [], bm = []; let dm = 0; for (let i = 0; i < N; i++) dm += C[i][i] / N;
    for (let j = 0; j < N; j++) {
      const O = oth[j]; for (const i of O) { const g = P[j].map((v, t) => v - beta[j][i] * P[i][t]), s = std(g) + 1e-6; gaps.push(g.map(v => v / s)); }
      const I = inverse(O.map((a, x) => Float64Array.from(O, (b, y) => C[a][b] + (x === y ? 1e-3 * dm : 0)))), w = I.map(r => r.reduce((s, v, x) => s + v * C[j][O[x]], 0)); bm.push(w);
      const g = P[j].map((v, t) => v - O.reduce((s, i, x) => s + w[x] * P[i][t], 0)), s = std(g) + 1e-6; bas.push(g.map(v => v / s));
    }
    const e = [...Array(N)].map(() => [...Array(N)].map(() => [...Array(4)].map(() => []))), ba = [], tests = {}; let ac, Gy, adf;
    for (const [name, V] of [['raw', Z], ['calm', q]]) {
      const D = [...V.map(v => v.subarray(2, T - 1)), ...V.map(v => v.subarray(1, T - 2)), ...V.map(v => v.subarray(0, T - 3)), ...V.map(v => v.subarray(3)), ...gaps, ...bas], K = D.length, L = n / SUB;
      const Gs = [...Array(SUB)].map(() => [...Array(K)].map(() => new Float64Array(K))), G = [...Array(K)].map(() => new Float64Array(K));
      for (let a = 0; a < K; a++) for (let b = 0; b <= a; b++) { let r = 0; for (let s = 0; s < SUB; s++) { const v = dot(D[a], D[b], s * L, (s + 1) * L); Gs[s][a][b] = Gs[s][b][a] = v; r += v; } G[a][b] = G[b][a] = r / n; }
      const lag = [...Array(3 * N).keys()], now = 3 * N, joint = [], single = [];
      for (let j = 0; j < N; j++) {
        const y = now + j, gp = oth[j].map((_, x) => 4 * N + j * (N - 1) + x), S = [...lag, ...gp], m = S.length, tj = tstats(G, S, y, n, m), ta = tstats(G, [...S, ...oth[j].map(i => now + i)], y, n, m), sd = a => Math.sqrt(G[a][a] + 1e-9);
        const tm = S.map(a => G[a][y] / (sd(a) * sd(y)) * Math.sqrt(n)), b = 4 * N + N * (N - 1) + j; (ba[j] = ba[j] || []).push(G[b][y] / (sd(b) * sd(y)) * Math.sqrt(n) / 3); joint.push(tj); single.push(tm);
        S.forEach((a, x) => { const l = x < 3 * N ? Math.floor(x / N) : 3, i = x < 3 * N ? x % N : oth[j][x - 3 * N]; e[j][i][l].push(tj[x], ta[x], tm[x], ...Gs.map(g => g[a][y] / Math.sqrt(L))); });
      }
      tests[name] = { joint, single };
      if (name === 'raw') {
        ac = Z.map((_, j) => [0, 1, 2].map(l => G[l * N + j][now + j])); Gy = Z.map((_, j) => Z.map((_, i) => G[now + j][now + i]));
        adf = Z.map((_, j) => oth[j].map((i, x) => { const g = 4 * N + j * (N - 1) + x, bo = beta[j][i], cv = G[g][now + j] - bo * G[g][now + i], vv = Gy[j][j] + bo * bo * Gy[i][i] - 2 * bo * Gy[j][i], w = cv / G[g][g]; return w / Math.sqrt(Math.max(vv - w * cv, 1e-6) / G[g][g] / n); }));
      }
    }
    for (let j = 0; j < N; j++) e[j][j][3] = new Array(22).fill(0);
    const A = Z.map((z, j) => { let k4 = 0, zero = 0, ab = 0; for (let t = 0; t < T; t++) { k4 += z[t] ** 4; zero += R[j][t] === 0; ab += Math.abs(z[t]); } return [...ac[j], Math.log(k4 / T), zero / T, ab / T, ...ba[j]]; });
    const pair = Z.map((_, j) => Z.map((_, i) => { const x = oth[j].indexOf(i); return [x < 0 ? 0 : adf[j][x] / 3, x < 0 ? 0 : Math.max(-3, Math.min(3, bm[j][x] * Math.sqrt(C[i][i] / C[j][j]))), Gy[j][i], C[j][i] / Math.sqrt(C[i][i] * C[j][j])]; }));
    return { e, A, pair, n, tests, adf, oth };
  }
  function linear(w, x) { const [m, k] = w.weight.shape, W = w.weight.data, o = new Float32Array(m); for (let r = 0; r < m; r++) { let s = w.bias.data[r]; const b = r * k; for (let c = 0; c < k; c++) s += W[b + c] * x[c]; o[r] = s; } return o; }
  function norm(w, x) { let m = 0; for (const v of x) m += v; m /= x.length; let s = 0; for (const v of x) s += (v - m) ** 2; s = Math.sqrt(s / x.length + 1e-5); return x.map((v, i) => (v - m) / s * w.weight.data[i] + w.bias.data[i]); }
  class Net {
    constructor(buffer, index) { this.p = {}; for (const [k, shape, off, len] of index.tensors) { const i = k.lastIndexOf('.'), m = k.slice(0, i); (this.p[m] = this.p[m] || {})[k.slice(i + 1)] = { shape, data: new Float32Array(buffer, off * 4, len) }; } this.cfg = index.cfg; }
    probs(R) {
      const ev = evidence(R), { e, A, pair, n } = ev, N = R.length, d = this.cfg.d, p = this.p, h = [], id = (j, i, l) => (j * N + i) * 4 + l, as = v => Math.asinh(v);
      for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) for (let l = 0; l < 4; l++) {
        const x = [...e[j][i][l].map(as), ...e[i][j][l].map(as), ...A[j], ...A[i], ...pair[j][i], ...pair[i][j], +(l === 0), +(l === 1), +(l === 2), +(l === 3), +(i === j), Math.log(n) / 7, Math.log(N) / 3];
        h.push(linear(p['inp.2'], linear(p['inp.0'], x).map(gelu)).map(gelu));
      }
      for (let b = 0; b < this.cfg.layers; b++) {
        const pr = [...Array(N * N)].map(() => new Float32Array(d)), tg = [...Array(N)].map(() => new Float32Array(d).fill(-Infinity)), sr = [...Array(N)].map(() => new Float32Array(d)), al = new Float32Array(d);
        for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) for (let l = 0; l < 4; l++) { const v = h[id(j, i, l)]; for (let c = 0; c < d; c++) { pr[j * N + i][c] += v[c] / 4; if (v[c] > tg[j][c]) tg[j][c] = v[c]; sr[i][c] += v[c] / (4 * N); al[c] += v[c] / (4 * N * N); } }
        for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) for (let l = 0; l < 4; l++) {
          const x = new Float32Array(5 * d), v = h[id(j, i, l)]; x.set(v); x.set(pr[j * N + i], d); x.set(tg[j], 2 * d); x.set(sr[i], 3 * d); x.set(al, 4 * d);
          const o = linear(p[`mix.${b}.3`], linear(p[`mix.${b}.1`], norm(p[`mix.${b}.0`], x)).map(gelu)); h[id(j, i, l)] = v.map((a, c) => a + o[c]);
        }
      }
      ev.p = [...Array(N)].map((_, j) => [...Array(N)].map((_, i) => [0, 1, 2, 3].map(l => 1 / (1 + Math.exp(-linear(p['out.1'], norm(p['out.0'], h[id(j, i, l)]))[0]))))); return ev;
    }
  }
  root.LinkPFN = { Net, evidence };
})(typeof window === 'undefined' ? module.exports : window);
