import numpy as np


def hit(score, label, fa=.05):
    """Share of real links found when 5% of the false ones slip through."""
    return float((score[label == 1] > np.quantile(score[label == 0], 1 - fa)).mean())


def auc(s, l):
    r = s.argsort(kind='stable').argsort() + 1.; p = l.sum(); return float((r[l == 1].sum() - p * (p + 1) / 2) / (p * (len(l) - p)))


def calibration(p, y, bins=10):
    b = np.minimum((p * bins).astype(int), bins - 1); rows = [(p[b == i].mean(), y[b == i].mean(), int((b == i).sum())) for i in range(bins) if (b == i).any()]
    return float(sum(abs(a - c) * k for a, c, k in rows) / len(p)), rows
