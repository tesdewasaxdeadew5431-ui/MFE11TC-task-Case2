                                                                               
"""Load source data and define reproducible grouping, partitioning, and feature families."""

import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 42
WEAR = ['Times of using TFT-A grinding disk', 'Times of using TFT-B grinding disk',
        'Use times of CF2-A grinding disc', 'Use times of CF2-B grinding disc']
CONSTANT = 'TFT grinding times'

def read_source(path):
    """Load and validate the expected numeric source schema and binary outcome."""
                                                                         
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        header = next(csv.reader(f), [])
    if len(set(header)) != 24 or len(header) != 24 or not set(WEAR + ['Y', CONSTANT]) <= set(header):
        raise ValueError('Expected 24 distinct columns including Y and the configured counters.')
    raw = pd.read_csv(path, skip_blank_lines=False)
    if not all(pd.api.types.is_numeric_dtype(t) for t in raw.dtypes):
        raise ValueError('Only numeric variables are supported.')
    if not np.isfinite(raw.to_numpy()).all() or set(raw.Y.unique()) != {0, 1}:
        raise ValueError('Expected finite data and a binary 0/1 outcome with both classes.')
    if len(raw) < 50 or (raw[WEAR] < 0).any().any():
        raise ValueError('Check sample size and counter signs.')
    return raw

def group_id(X):
    """Assign a compact identifier to each distinct full-input row."""
                                                                                     
    return pd.factorize(pd.MultiIndex.from_frame(X), sort=False)[0]

def audit(raw, groups):
    """Summarize dataset size, label consistency, duplicates, constants, and counter decreases."""
                                                                                    
    labels = raw.groupby(groups).Y.nunique()
    return dict(n=len(raw), columns=len(raw.columns), positives=int(raw.Y.sum()),
                missing=int(raw.isna().sum().sum()), repeats=int(raw.duplicated().sum()),
                x_groups=len(labels), conflicting_groups=int((labels > 1).sum()),
                constants=raw.columns[raw.nunique() == 1].tolist(),
                counter_decreases={k: int((raw[k].diff() < 0).sum()) for k in WEAR})

def partitions(X, y, groups):
    """Yield grouped, blocked, purged, and rolling-window train/test partitions."""
                                                                                       
    fold = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    tr, te = next(fold.split(X, y, groups))
    if np.intersect1d(groups[tr], groups[te]).size:
        raise RuntimeError('Groups crossed the random partition.')
    yield 'grouped', tr, te, 0
    index = np.arange(len(y))
    cut = len(y) * 8 // 10
    tr, te = index[:cut], index[cut:]
    yield 'blocked', tr, te, 0
    # Purge training rows whose input group also appears in the test block.
    keep = ~np.isin(groups[tr], groups[te])
    if not keep.all():
        yield 'purged', tr[keep], te, int((~keep).sum())
                                                                               
    for left in range(4, 8):
        a, b = len(y) * left // 10, len(y) * (left + 1) // 10
        tr, te = index[:a], index[a:b]
        keep = ~np.isin(groups[tr], groups[te])
        yield f'window_{10*left}_{10*(left+1)}', tr[keep], te, int((~keep).sum())

def fingerprint(indices):
    """Return a stable SHA-256 fingerprint for an ordered sequence of row indices."""
                                                                                    
    return sha256(np.asarray(indices, dtype='<i8').tobytes()).hexdigest()

def families(train):
    """Split varying training columns into full, wear-counter, and process feature families."""
                                                                    
    active = train.columns[train.nunique() > 1].tolist()
    return {'full': active, 'wear': [c for c in active if c in WEAR],
            'process': [c for c in active if c not in WEAR]}
