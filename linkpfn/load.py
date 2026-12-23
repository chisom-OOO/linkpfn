import os
import torch
from .model import LinkNet

HERE = os.path.dirname(__file__)


def load(path=None):
    k = torch.load(path or os.path.join(HERE, 'linkpfn.pt'), map_location='cpu', weights_only=True); net = LinkNet(**k['cfg']); net.load_state_dict(k['state']); return net.eval()
