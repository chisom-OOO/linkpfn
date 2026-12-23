"""python tools/train.py MINUTES [--out linkpfn/linkpfn.pt] [--resume]   Trains on simulated markets only."""
import argparse, os, random, sys, time
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from linkpfn.sim import markets
from linkpfn.model import LinkNet, evidence
p = argparse.ArgumentParser(); p.add_argument('minutes', type=float); p.add_argument('--out', default='linkpfn/linkpfn.pt'); p.add_argument('--resume', action='store_true')
p.add_argument('--lr', type=float, default=2e-3); p.add_argument('--seed', type=int, default=0); a = p.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed); net = LinkNet()
if a.resume: net.load_state_dict(torch.load(a.out)['state'])
print(sum(q.numel() for q in net.parameters()), 'parameters', flush=True)
opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=1e-3); ema = [q.detach().clone() for q in net.parameters()]
t0 = last = time.time(); i = 0; avg = None; seen = 0
def save(): torch.save(dict(state=dict(zip([k for k, _ in net.named_parameters()], ema)), cfg=net.cfg, steps=i, markets=seen), a.out)
while (el := (time.time() - t0) / 60) < a.minutes:
    for g in opt.param_groups: g['lr'] = a.lr * min(1, (i + 1) / 100) * max(.02, 1 - el / a.minutes)
    N = random.choice([3, 3, 4, 5, 6, 8, 10, 12]); T = random.choice([250, 500, 1000, 1000, 1000, 1500]); B = max(4, min(64, int(64 * 25 / N ** 2 * 1000 / T)))
    R, L = markets(B, N, T, (1 << 40) + a.seed * (1 << 32) + i, clean=random.random() < .15); seen += B
    e, A, pr, n, _ = evidence(torch.from_numpy(R)); off = ~torch.eye(N).bool()
    loss = F.binary_cross_entropy_with_logits(net(e, A, pr, n)[:, off], torch.from_numpy(L)[:, off])
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); i += 1; dc = min(.999, i / (i + 10))
    with torch.no_grad(): torch._foreach_lerp_(ema, list(net.parameters()), 1 - dc)
    avg = loss.item() if avg is None else .99 * avg + .01 * loss.item()
    if i % 200 == 0: print(i, f'{el:.1f} min, loss {avg:.4f}', flush=True)
    if time.time() - last > 120: save(); last = time.time()
save(); print('done', i, 'steps,', seen, 'markets')
