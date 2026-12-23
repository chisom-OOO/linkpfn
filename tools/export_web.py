"""Writes the weights in the form the browser demo reads."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..')); from linkpfn.load import load
net = load(); T, off, buf = [], 0, []
for k, v in net.state_dict().items(): a = v.numpy().astype('<f4').ravel(); T.append([k, list(v.shape), off, len(a)]); off += len(a); buf.append(a)
np.concatenate(buf).tofile('web/weights.bin'); json.dump(dict(cfg=net.cfg, tensors=T), open('web/weights.json', 'w'))
