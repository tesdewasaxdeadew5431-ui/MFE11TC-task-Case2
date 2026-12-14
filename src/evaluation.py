                                                                 
"""Compute classification counts, performance metrics, and screening rules."""

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from .design import WEAR

def ratio(a, b):
    """Return a floating-point ratio, or NaN when the denominator is zero."""
    return float(a / b) if b else np.nan

def counts(y, flag):
    """Compute confusion counts and classification rates for paired labels and flags."""
                                                                               
    pos, alert = np.asarray(y) == 1, np.asarray(flag, dtype=bool)
    if pos.shape != alert.shape or pos.ndim != 1 or not len(pos):
        raise ValueError('Require non-empty paired vectors.')
    tp, fp = int((pos & alert).sum()), int((~pos & alert).sum())
    tn, fn = int((~pos & ~alert).sum()), int((pos & ~alert).sum())
    return dict(n=len(pos), positives=tp+fn, tp=tp, fp=fp, tn=tn, fn=fn,
                prevalence=ratio(tp+fn, len(pos)), alert_rate=ratio(tp+fp, len(pos)),
                precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                f1=ratio(2*tp, 2*tp+fp+fn), unflagged_rate=ratio(fn, tn+fn))

def evaluate(y, score):
    """Compute threshold metrics plus average precision and AUC for numeric scores."""
                                                                       
    if not np.isfinite(score).all():
        raise ValueError('Nonfinite score.')
    out = counts(y, score >= 0.5)
    ap = auc = np.nan
    if 0 < out['positives'] < len(y):
        ap, auc = average_precision_score(y, score), roc_auc_score(y, score)
    return dict(**out, ap=ap, auc=auc, ap_gap=ap-out['prevalence'])

def rules(frame):
    """Yield counter-threshold screening rules at several relative limits and node cutoffs."""
                                                                               
    cf, tft = frame[WEAR[3]].to_numpy(), frame[WEAR[1]].to_numpy()
    for percent in (100, 95, 105):
        a, b = cf > 500*percent, tft > 600*percent
        yield f'cf_{percent}', a
        yield f'tft_{percent}', b
        yield f'both_{percent}', a & b
    yield 'node_cf', cf > 53761
    yield 'node_tft', tft > 63443

def equal_load(score, k):
    """Select exactly k highest-scoring rows stably and report the size of any cutoff tie."""
                                                                                    
    if not 0 <= k <= len(score):
        raise ValueError('Invalid review count.')
    # Stable sorting makes tie selection deterministic.
    order = np.argsort(-score, kind='stable')
    flag = np.zeros(len(score), dtype=bool)
    flag[order[:k]] = True
    tied = 0
    if 0 < k < len(score) and score[order[k-1]] == score[order[k]]:
        tied = int(np.sum(score == score[order[k]]))
    return flag, tied
