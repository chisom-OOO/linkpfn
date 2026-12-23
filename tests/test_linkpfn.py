import json, os, shutil, subprocess, sys
import numpy as np, pytest, torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from linkpfn import detect, probabilities
from linkpfn.sim import markets
from linkpfn.load import load
ROOT = os.path.join(os.path.dirname(__file__), '..')


def make(T=1001, seed=0):
    r = np.random.default_rng(seed); x = r.normal(size=(T, 4)); x[2:, 1] += .4 * x[:-2, 0]; p = x.cumsum(0)
    for t in range(1, T): p[t, 3] = p[t - 1, 3] + x[t, 3] - .15 * (p[t - 1, 3] - p[t - 1, 2])
    return 100 * np.exp(p / 1000)


def test_finds_planted_links():
    got = {(l.source, l.target, l.kind, l.lag) for l in detect(make(), list('ABCD'))}
    assert ('A', 'B', 'lead-lag', 2) in got and ('C', 'D', 'pull-back', None) in got and len(got) <= 4


def test_quiet_on_random_walks():
    r = np.random.default_rng(1); n = sum(len(detect(100 * np.exp(r.normal(size=(1001, 5)).cumsum(0) / 1000), threshold=.8)) for _ in range(20)); assert n <= 3


def test_order_and_units_do_not_matter():
    p = make(); a = probabilities(p); q = [2, 0, 3, 1]; b = probabilities(p[:, q] * np.array([1, 10, .01, 1000])); assert np.abs(a[q][:, q] - b).max() < 1e-3



def test_bad_input():
    for bad in (np.ones((100, 3)), np.full((500, 3), np.nan), np.ones((500, 3))):
        with pytest.raises(ValueError): detect(bad)


def test_simulator_repeats():
    a, b = markets(5, 4, 300, 9), markets(5, 4, 300, 9); assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]); assert markets(5, 4, 300, 9, null=True)[1].sum() == 0


@pytest.mark.skipif(not shutil.which('node'), reason='needs node')
def test_browser_matches(tmp_path):
    n = load(); c = []
    for N, T in ((3, 1000), (6, 700)):
        R, _ = markets(2, N, T, 77); p, _ = n.probs(torch.from_numpy(R)); c += [dict(R=R[i].tolist(), p=p[i].tolist()) for i in range(2)]
    f = tmp_path / 'c.json'; f.write_text(json.dumps(c)); o = json.loads(subprocess.check_output(['node', os.path.join(ROOT, 'tests', 'browser_check.js'), str(f)])); assert o['worst'] < 1e-3
