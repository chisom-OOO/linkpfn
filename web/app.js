(async () => {
  const [buf, idx] = window.LINKPFN_DATA || await Promise.all([fetch('weights.bin').then(r => r.arrayBuffer()), fetch('weights.json').then(r => r.json())]);
  const net = new LinkPFN.Net(buf, idx), N = 6, W = 1003, $ = s => document.querySelector(s), still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const pos = [...Array(N)].map((_, i) => { const a = -Math.PI / 2 + i * 2 * Math.PI / N; return [170 + 122 * Math.cos(a), 155 + 118 * Math.sin(a)]; }), NAME = 'ABCDEF', COL = ['#1d55e5', '#d1006c'];
  let links = [], kind = 0, R, H, P, S, tick, drag = null, since = 0;
  const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(6.2831853 * Math.random());
  function reset() { R = [...Array(N)].map(() => []); H = [...Array(3)].map(() => new Float64Array(N)); P = new Float64Array(N); S = new Float64Array(N); tick = 0; run(W + 40); }
  function run(k) {
    const nz = +$('#noise').value / 100;
    for (; k > 0; k--) {
      const f = .7 * gauss(), x = new Float64Array(N);
      for (let j = 0; j < N; j++) { const g = gauss(); x[j] = f + (Math.random() < .03 ? 2.6 : .9) * g; }
      for (const l of links) x[l.j] += l.k ? -l.s * .32 * (P[l.j] - P[l.i]) : l.s * l.sign * H[l.lag - 1][l.i];
      for (let j = 0; j < N; j++) { P[j] += x[j]; const s = nz * (Math.random() < .5 ? 1 : -1); R[j].push(x[j] + s - S[j]); S[j] = s; if (R[j].length > W) R[j].shift(); }
      H = [x, H[0], H[1]]; tick++;
    }
  }
  const path = (i, j, off) => { const [a, b] = pos[i], [c, d] = pos[j], x = c - a, y = d - b, L = Math.hypot(x, y), mx = (a + c) / 2 - y / L * off, my = (b + d) / 2 + x / L * off, u = Math.hypot(mx - a, my - b), v = Math.hypot(c - mx, d - my), r = 19; return { d: `M${a + (mx - a) / u * r} ${b + (my - b) / u * r}Q${mx} ${my} ${c - (c - mx) / v * (r + 7)} ${d - (d - my) / v * (r + 7)}`, x: (a + 2 * mx + c) / 4, y: (b + 2 * my + d) / 4 }; };
  function ring(sel, E, edit) {
    const id = sel.slice(1); let h = '<defs>' + COL.map((c, k) => `<marker id="${id}${k}" viewBox="0 0 10 10" refX="3" refY="5" markerWidth="11" markerHeight="11" markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0L10 5L0 10z" fill="${c}"/></marker>`).join('') + '</defs>';
    E.forEach((e, n) => { const q = path(e.i, e.j, e.k ? 34 : 16), w = 1.4 + 3.6 * e.w; h += `<g class="edge" data-n="${n}" opacity="${e.faint ? .28 : 1}">${edit ? `<path d="${q.d}" fill="none" stroke="transparent" stroke-width="18"/>` : ''}<path d="${q.d}" fill="none" stroke="${COL[e.k]}" stroke-width="${w}" ${e.k ? 'stroke-dasharray="8 5"' : ''} marker-end="url(#${id}${e.k})"/>${e.k ? '' : `<circle cx="${q.x}" cy="${q.y}" r="8.5" fill="#f2f7f4"/><text class="lag" x="${q.x}" y="${q.y}" fill="${COL[0]}">${e.lag}</text>`}</g>`; });
    pos.forEach(([x, y], i) => h += `<g class="node" data-i="${i}"><circle cx="${x}" cy="${y}" r="17" ${edit ? `tabindex="0" role="button" aria-label="Asset ${NAME[i]}"` : ''}/><text x="${x}" y="${y}">${NAME[i]}</text></g>`);
    $(sel + ' svg').innerHTML = h;
  }
  const has = (i, j, k) => links.some(l => l.i === i && l.j === j && l.k === k);
  function tell(sel, E) { const f = E.filter(e => !e.faint), pairs = [...new Set(f.map(e => e.i + ',' + e.j + ',' + e.k))].map(s => s.split(',').map(Number)), good = pairs.filter(p => has(...p)).length, bad = pairs.length - good; $(sel).innerHTML = `Found <b>${good} of ${links.length}</b>. ${bad ? `<b>${bad}</b> ${bad > 1 ? "aren't" : "isn't"} real.` : 'No false links.'}`; }
  const Q = z => { const t = 1 / (1 + .2316419 * Math.abs(z)); return 2 * .39894228 * Math.exp(-z * z / 2) * t * (.31938153 + t * (-.356563782 + t * (1.781477937 + t * (-1.821255978 + t * 1.330274429)))); };
  function granger(Z) {           // pairwise Granger with three own lags, Benjamini-Hochberg at 5%; Engle-Granger at its 5% critical value
    const n = Z[0].length - 3, L = l => Z.map(z => z.subarray(3 - l, 3 - l + n)), X = [L(0), L(1), L(2), L(3)], dot = (a, b) => { let s = 0; for (let t = 0; t < n; t++) s += a[t] * b[t]; return s / n; }, out = [];
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) if (i !== j) for (let l = 1; l < 4; l++) {
      const D = [X[l][i], X[1][j], X[2][j], X[3][j]], y = X[0][j], A = D.map((a, r) => [...D.map(b => dot(a, b)), dot(a, y), +(r === 0)]), G = A.map(r => r.slice(0, 5));
      for (let c = 0; c < 4; c++) { const d = A[c][c]; for (let k = 0; k < 6; k++) A[c][k] /= d; for (let r = 0; r < 4; r++) if (r !== c) { const f = A[r][c]; for (let k = 0; k < 6; k++) A[r][k] -= f * A[c][k]; } }
      let s2 = dot(y, y); for (let r = 0; r < 4; r++) s2 -= A[r][4] * G[r][4]; out.push({ i, j, k: 0, lag: l, z: A[0][4] / Math.sqrt(s2 * A[0][5] / n) });
    }
    out.forEach(o => o.p = Q(o.z)); out.sort((a, b) => a.p - b.p); let c = -1; out.forEach((o, r) => { if (o.p <= .05 * (r + 1) / out.length) c = r; }); return out.slice(0, c + 1);
  }
  const best = E => { const m = {}; for (const e of E) { const k = e.i + ',' + e.j + ',' + e.k; if (!m[k] || e.w > m[k].w) m[k] = e; } return Object.values(m); };
  function look() {
    const X = R.map(r => Float64Array.from(r)), ev = net.probs(X), E = [], F = granger(X.map(r => r)).map(o => ({ ...o, w: Math.min(1, Math.abs(o.z) / 8) }));
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) if (i !== j) for (let l = 0; l < 4; l++) { const p = ev.p[j][i][l]; if (p > .25) E.push({ i, j, k: +(l === 3), lag: l + 1, w: p, faint: p <= .5 }); }
    ev.adf.forEach((r, j) => r.forEach((t, x) => { if (t < -3.34) F.push({ i: ev.oth[j][x], j, k: 1, w: .5 }); }));
    ring('#net', best(E)); ring('#std', best(F)); tell('#s1', best(E)); tell('#s2', best(F)); $('#s0').innerHTML = links.length ? `<b>${links.length}</b> link${links.length > 1 ? 's' : ''}. ${Math.min(since, 1000) < 1000 ? `The last ${since} of 1,000 ticks include your change.` : 'All 1,000 ticks include them.'}` : 'No links. Anything found is a mistake.'; $('#count').textContent = `Reading the last 1,000 ticks of ${tick.toLocaleString('en-GB')}`;
  }
  const cv = $('#px'), g = cv.getContext('2d');
  function prices() {
    const w = cv.clientWidth, h = 190, d = devicePixelRatio || 1; if (cv.width !== Math.round(w * d)) { cv.width = w * d; cv.height = h * d; } g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, h);
    const C = R.map(r => { let c = 0; return r.map(v => c += v); }), lo = Math.min(...C.map(c => Math.min(...c))), hi = Math.max(...C.map(c => Math.max(...c))), y = v => 12 + (h - 24) * (1 - (v - lo) / (hi - lo || 1)); g.lineWidth = 1.3; g.font = '700 14px Bricolage,sans-serif'; g.textBaseline = 'middle';
    const ends = C.map((c, j) => ({ j, y: y(c[c.length - 1]) })).sort((a, b) => a.y - b.y); ends.forEach((e, k) => { if (k && e.y < ends[k - 1].y + 14) e.y = ends[k - 1].y + 14; }); const over = Math.max(0, ends[N - 1].y - h + 10);
    C.forEach((c, j) => { g.strokeStyle = `hsl(${158 + j * 6} ${50 - j * 6}% ${16 + j * 9}%)`; g.beginPath(); c.forEach((v, t) => g.lineTo(t / (W - 1) * (w - 26), y(v))); g.stroke(); }); g.fillStyle = '#103a31'; for (const e of ends) g.fillText(NAME[e.j], w - 18, e.y - over);
  }
  const redraw = () => ring('#draw', links.map(l => ({ ...l, w: l.s / .35 })), true), add = (i, j) => { if (i === j || i == null || has(i, j, kind)) return; links.push({ i, j, k: kind, s: +$('#str').value / 100, sign: 1, lag: 1 + Math.floor(3 * Math.random()) }); since = 0; redraw(); };
  const svg = $('#draw svg'), at = e => { const n = document.elementFromPoint(e.clientX, e.clientY)?.closest('#draw .node'); return n ? +n.dataset.i : null; };
  svg.addEventListener('pointerdown', e => { const i = at(e); if (i != null) { drag = i; e.preventDefault(); } else { const g = e.target.closest('.edge'); if (g) { links.splice(+g.dataset.n, 1); since = 0; redraw(); } } });
  svg.addEventListener('pointermove', e => { if (drag == null) return; const b = svg.getBoundingClientRect(), x = (e.clientX - b.left) / b.width * 340, y = (e.clientY - b.top) / b.height * 310; let l = svg.querySelector('#rubber'); if (!l) { l = document.createElementNS('http://www.w3.org/2000/svg', 'line'); l.id = 'rubber'; l.setAttribute('stroke-width', 3); l.setAttribute('pointer-events', 'none'); svg.prepend(l); } l.setAttribute('stroke', COL[kind]); l.setAttribute('x1', pos[drag][0]); l.setAttribute('y1', pos[drag][1]); l.setAttribute('x2', x); l.setAttribute('y2', y); });
  addEventListener('pointerup', e => { if (drag == null) return; const j = at(e); svg.querySelector('#rubber')?.remove(); add(drag, j); drag = null; });
  let pick = null; svg.addEventListener('keydown', e => { if (e.key !== 'Enter' && e.key !== ' ') return; e.preventDefault(); const i = +e.target.closest('.node').dataset.i; if (pick == null) pick = i; else { add(pick, i); pick = null; } });
  [0, 1].forEach(k => $('#k' + k).onclick = () => { kind = k; $('#k0').ariaPressed = String(k === 0); $('#k1').ariaPressed = String(k === 1); });
  $('#clear').onclick = () => { links = []; since = 0; redraw(); };
  function mix() { links = []; const used = new Set(); let n = 0; while (n < 5) { const i = Math.floor(N * Math.random()), j = Math.floor(N * Math.random()); if (i === j || used.has(i + ',' + j) || used.has(j + ',' + i)) continue; used.add(i + ',' + j); links.push({ i, j, k: +(n > 2), s: .12 + .12 * Math.random(), sign: 1, lag: 1 + Math.floor(3 * Math.random()) }); n++; } since = 1000; reset(); redraw(); look(); prices(); }
  $('#mix').onclick = mix; mix();
  let last = 0, seen = true; new IntersectionObserver(e => seen = e[0].isIntersecting).observe($('.rings'));
  (function frame(t) { if (seen && !document.hidden && t - last > (still ? 1500 : 420)) { last = t; const k = still ? 200 : 60; run(k); since += k; look(); prices(); } requestAnimationFrame(frame); })(0);
})();
