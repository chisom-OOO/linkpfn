"""Fills the README, the paper's numbers and the demo page from results/. Run after any evaluation."""
import json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from linkpfn.load import load
r = lambda n: json.load(open(f'results/{n}.json')); S, K, E, P = r('simulated'), r('kill_test'), r('earlier_model'), r('pcmci'); a = S['market-style 6x1000']; pc = lambda x: f'{100 * x:.0f}'
best = lambda q, k: q[k]['hit'][q[k]['best']]; G = 'Granger / Engle-Granger'
V = dict(LL=pc(a['lead-lag']['hit']['network']), LLb=pc(best(a, 'lead-lag')), PB=pc(a['pull-back']['hit']['network']), PBb=pc(best(a, 'pull-back')), Null=f"{S['null']['network50']:.1f}", NullV=f"{min(S['null']['var_bh'], S['null']['granger_bh']):.1f}", NullG=f"{S['null']['granger_bh']:.1f}", Cal=f"{100 * a['calibration']:.1f}",
    Ms=f"{r('speed')['ms']:.1f}", Params=f"{sum(p.numel() for p in load().parameters()):,}", PC=f"{P['PCMCI']['auc']:.2f}", PCo=f"{P['network']['auc']:.2f}", PCh=pc(P['PCMCI']['hit']), PCoh=pc(P['network']['hit']), CP=f"{max(v['auc'] for k, v in E.items() if k.startswith('CP')):.2f}", CPo=f"{E['linkpfn']['auc']:.2f}",
    KLL=pc(K['main']['lead-lag']['rates']['network']), KLLb=pc(K['main']['lead-lag']['rates'][K['main']['lead-lag']['best']]), KPB=pc(K['main']['pull-back']['rates']['network']), KPBb=pc(K['main']['pull-back']['rates'][K['main']['pull-back']['best']]), KG=pc(K['main']['lead-lag']['rates'][G]), KCal=f"{K['main']['calibration']:.3f}", KBnet=pc(K['bounce']['lead-lag']['rates']['network']), KBstd=pc(K['bounce']['lead-lag']['rates'][K['bounce']['lead-lag']['best']]))
SHORT = {'rule: the one that moves less often follows': 'Rule', 'cross-correlation / single regression': 'One', 'joint regression (VAR)': 'Var', G: 'Gr', 'Granger + how common each lag is': 'GrL', 'LinkPFN, simulator only': 'Sim', 'every test + how often each moves, fitted': 'Fit', 'control: real prices only': 'Ctl', 'LinkPFN, then real prices': 'Net'}
def real(path, tag):
    """Reads what tools/real_crypto.py printed."""
    t = open(path).read(); T = {}; m = re.search(r'(\d+) windows, (\S+) to (\S+) \|.*lag 1 ([\d.]+), lag 2 ([\d.]+), lag 3 ([\d.]+), pull-back ([\d.]+)', t); V[tag + 'Win'] = m[1]; V[tag + 'Base'] = pc(float(m[4])); V[tag + 'PBbase'] = f'{100 * float(m[7]):.1f}'
    for k, s in SHORT.items():
        q = re.search('^' + re.escape(k) + r'\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)', t, re.M).groups(); T[s] = q; V[tag + s] = q[1]; V[tag + s + 'PB'] = q[3]; V[tag + s + 'All'] = q[0]
        d = re.search(r'^  ' + re.escape(k) + r'\s+([+-][\d.]+) \[([+-][\d.]+),([+-][\d.]+)\]', t, re.M)
        if d: V[tag + 'D' + s], V[tag + 'D' + s + 'lo'], V[tag + 'D' + s + 'hi'] = d.groups()
        o = re.search(r'^  ' + re.escape(k) + r'\s+lead-lag (\d+)% of (\d+) / .*?error ([\d.]+) \| pull-back (?:(\d+)% of (\d+)|none) / .*?error ([\d.]+)', t, re.M)
        if o: V[tag + 'O' + s], V[tag + 'O' + s + 'n'], V[tag + 'E' + s], V[tag + 'P' + s], V[tag + 'P' + s + 'n'] = o[1], o[2], pc(float(o[3])), o[4] or '0', o[5] or '0'
        f = re.search(r'^  ' + re.escape(k) + r'\s+([+-][\d.]+)% \[', t, re.M)
        if f: V[tag + 'F' + s] = f[1]
    V[tag + 'Long'] = re.search(r'20x the history\)\s+([\d.]+)', t)[1]; V[tag + 'Flas'] = re.search(r'^  lasso\s+([+-][\d.]+)%', t, re.M)[1]; return T
OLD, NEW = real('results/real_exam.log', 'O'), real('results/real_2025_2026.log', 'N'); V = {k: v.lstrip('+') for k, v in V.items()}
def fill(src, dst, wrap=lambda s: s):
    s = open(src).read(); s = re.sub(r'@(\w+)@', lambda q: V[q[1]], s); open(dst, 'w').write(wrap(s))
fill('tools/README.template.md', 'README.md'); page = open('web/index.template.html').read(); fill('tools/body.template.html', 'web/index.html', lambda b: page.replace('@BODY@', b))
def rows():
    n = {'market-style 3x1000': '3 assets', 'market-style 6x1000': '6 assets', 'market-style 12x1000': '12 assets', '15 assets (unseen size)': '15 assets$^{*}$', 'clean, steady links': 'Clean prices, steady links', 'very fat tails (df 2.3, unseen)': 'Very fat tails$^{*}$', 'heavy bounce (1.2 sd, unseen)': 'Heavy bounce$^{*}$'}
    return '\n'.join(f"{v} & {pc(S[k]['lead-lag']['hit']['network'])} & {pc(best(S[k], 'lead-lag'))} & {pc(S[k]['pull-back']['hit']['network'])} & {pc(best(S[k], 'pull-back'))} & {100 * S[k]['calibration']:.1f} \\\\" for k, v in n.items())
def realrows():
    n = [('Rule', 'One-line rule'), ('One', 'Single regression'), ('Var', 'Joint regression'), ('Gr', 'Granger, Engle-Granger'), ('Fit', 'All of these, fitted'), None, ('Sim', 'Simulator only'), ('Ctl', 'Real prices only'), ('Net', 'Simulator, then real')]
    return '\n'.join('\\midrule' if x is None else f"{x[1]} & " + ' & '.join(q[1:] for q in (OLD[x[0]][1], OLD[x[0]][3], NEW[x[0]][1], NEW[x[0]][3])) + ' \\\\' for x in n)
open('paper/numbers.tex', 'w').write('% written by tools/collect.py\n' + '\n'.join(f'\\newcommand{{\\N{k}}}{{{v}}}' for k, v in V.items()) + '\n\\newcommand{\\SimRows}{' + rows() + '}\n\\newcommand{\\RealRows}{' + realrows() + '}\n'); import shutil; os.makedirs('paper/figures', exist_ok=True); [shutil.copy(f'assets/{f}.png', 'paper/figures') for f in ('simulated', 'real')]
