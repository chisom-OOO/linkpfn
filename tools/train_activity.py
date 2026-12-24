"""python tools/train_activity.py MINUTES     Starts from linkpfn.pt and trains on sim_activity.py. Writes results/activity-start.pt"""
import os, random, sys, time, warnings
import torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); warnings.filterwarnings('ignore')
from linkpfn.sim_activity import markets; from linkpfn.load import load; from linkpfn.model import LinkNet, evidence
MIN, OUT = float(sys.argv[1]), os.path.join(os.path.dirname(__file__), '..', 'results', 'activity-start.pt'); random.seed(1); torch.manual_seed(1)
net = LinkNet(activity=True); net.load_state_dict(load().state_dict(), strict=False); lr = 1e-3; opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=1e-3); ema = [q.detach().clone() for q in net.parameters()]; t0 = time.time(); i = seen = 0; avg = None
while (el := (time.time() - t0) / 60) < MIN:
    for g in opt.param_groups: g['lr'] = lr * min(1, (i + 1) / 100) * max(.02, 1 - el / MIN)
    N = random.choice([4, 5, 6, 6, 6, 8]); T = random.choice([500, 1000, 1000, 1000]); B = max(8, min(64, int(64 * 25 / N ** 2 * 1000 / T))); R, L, V = markets(B, N, T, (1 << 44) + i, clean=random.random() < .1); seen += B
    e, A, p, n, _ = evidence(torch.from_numpy(R)); off = ~torch.eye(N).bool(); V = torch.from_numpy(V); V[..., 0] = (V[..., 0] - V[..., 0].mean(1, keepdim=True)).clamp(-5, 5)
    loss = F.binary_cross_entropy_with_logits(net(e, A, p, n, None if random.random() < .15 else V)[:, off], torch.from_numpy(L)[:, off]); opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); i += 1; dc = min(.998, i / (i + 10))
    with torch.no_grad(): torch._foreach_lerp_(ema, list(net.parameters()), 1 - dc)
    avg = loss.item() if avg is None else .98 * avg + .02 * loss.item()
    if i % 100 == 0: print(i, f'{el:.1f} min, loss {avg:.4f}', flush=True)
torch.save(dict(state=dict(zip([k for k, _ in net.named_parameters()], ema)), cfg=net.cfg, markets=seen), OUT); print('done', i, 'steps,', seen, 'markets')
