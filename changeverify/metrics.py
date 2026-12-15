"""Pixel counts for binary, class membership and ordered transitions.

Accumulate counts over image pairs before computing any scores.
"""

import numpy as np


def counts(prediction, reference):
    p, g = np.asarray(prediction, bool), np.asarray(reference, bool)
    if p.shape != g.shape or p.ndim < 2:
        raise ValueError("Expected matched masks with spatial dimensions last")
    tp = (p & g).sum((-2, -1))
    return np.stack([tp, p.sum((-2, -1)) - tp, g.sum((-2, -1)) - tp], axis=-1)


def metrics(t):
    tp, fp, fn = np.moveaxis(np.asarray(t, dtype=np.float64), -1, 0)

    def div(a, b):
        return np.divide(100 * a, b, out=np.zeros_like(a), where=b > 0)

    return np.stack(
        [
            div(tp, tp + fp),
            div(tp, tp + fn),
            div(tp, tp + fp + fn),
            div(2 * tp, 2 * tp + fp + fn),
        ],
        -1,
    )


def ordered_counts(pred, gt):
    """A class error on a correctly located change counts as one FP and one FN."""
    if pred.shape != gt.shape or pred.shape[0] != 2:
        raise ValueError("Expected aligned endpoint maps [2,H,W]")
    p = (pred > 0).all(0)
    g = (gt > 0).all(0)
    tp = int((p & g & (pred == gt).all(0)).sum())
    return np.array([tp, int(p.sum()) - tp, int(g.sum()) - tp])


def agreement_counts(forward, reverse):
    """Reverse is still in swapped order on entry."""
    if forward.shape != reverse.shape or forward.shape[0] != 2:
        raise ValueError("Expected aligned endpoint maps")
    union = (forward > 0).any(0) | (reverse > 0).any(0)
    return np.array([((forward == reverse[::-1]).all(0) & union).sum(), union.sum()])


def bootstrap(x, statistic, draws=10000, seed=763315):
    """Paired image bootstrap. Statistic must accept pooled counts with leading draw axis."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if not n or draws < 1:
        raise ValueError("Expected positive pair and draw counts")
    rng = np.random.default_rng(seed)
    samples = []
    for start in range(0, draws, 100):
        b = min(100, draws - start)
        ids = rng.integers(n, size=(b, n))
        weights = np.asarray([np.bincount(i, minlength=n) for i in ids], float)
        samples.append(statistic((weights @ x.reshape(n, -1)).reshape((b,) + x.shape[1:])))
    point = statistic(x.sum(0, keepdims=True))[0]
    lower, upper = np.percentile(np.concatenate(samples), [2.5, 97.5], axis=0)
    return np.stack([point, lower, upper], axis=-1)
