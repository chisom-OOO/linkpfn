const fs = require('fs'), { LinkPFN } = require('../web/linkpfn.js'), b = fs.readFileSync(__dirname + '/../web/weights.bin'), net = new LinkPFN.Net(b.buffer.slice(b.byteOffset, b.byteOffset + b.length), JSON.parse(fs.readFileSync(__dirname + '/../web/weights.json')));
const cases = JSON.parse(fs.readFileSync(process.argv[2])); let worst = 0, t = Date.now();
for (const c of cases) { const p = net.probs(c.R.map(r => Float64Array.from(r))).p; c.p.forEach((a, j) => a.forEach((x, i) => x.forEach((v, l) => { if (i !== j) worst = Math.max(worst, Math.abs(v - p[j][i][l])); }))); }
console.log(JSON.stringify({ worst, ms: (Date.now() - t) / cases.length }));
