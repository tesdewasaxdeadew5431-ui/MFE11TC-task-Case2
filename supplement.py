\
"""Generate supplementary operating-point, capacity, weighting, and robustness results."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits

from src.design import WEAR, families, group_id, partitions, read_source
from src.evaluation import counts, equal_load, evaluate
from src.models import models

def triggers(frame):
    """Yield limit, warning, and strict masks for the CF2-B and TFT-B counters."""
                                                                                     
    cf, tf = (frame[x].to_numpy() for x in (WEAR[3], WEAR[1]))
    for label, a, b in [('limit', cf >= 50000, tf >= 60000),
                        ('warning', cf >= 49800, tf >= 59800),
                        ('strict', cf > 50000, tf > 60000)]:
        yield label, {'cf': a, 'tf': b, 'both': a & b, 'either': a | b}

def workload(y, score, k, reference):
    """Compare a fixed-budget selection with the joint rule and bound true positives under ties."""
                                                                                   
    chosen, tied = equal_load(score, k)
    row = counts(y, chosen)
    # Bound true positives by placing cutoff ties on the most or least favourable side.
    low = high = row['tp']
    if tied:
        border = np.sort(score)[-k]
        inside = score > border
        free = k - int(inside.sum())
        locked = int(y[inside].sum())
        good = int(y[score == border].sum())
        low = locked + max(0, free - (tied-good))
        high = locked + min(free, good)
    pos = y == 1
    gain = int((pos & chosen & ~reference).sum())
    loss = int((pos & ~chosen & reference).sum())
    if row['tp'] != int(y[reference].sum()) + gain - loss or not low <= row['tp'] <= high:
        raise ValueError('Paired comparison failed.')
    return dict(k=k, cutoff_ties=tied, tp_min=low, tp_max=high,
                gain_vs_joint=gain, loss_vs_joint=loss, **row)

def fit_scores(X, y, tr, te, reduced=True):
    """Yield predicted scores for logistic and forest models across eligible feature families."""
                                                                        
    active = families(X.iloc[tr])
    for subset, cols in active.items():
        if not reduced and subset != 'full':
            continue
        for name in ('logistic', 'forest'):
            model = models()[name].fit(X.iloc[tr][cols], y[tr])
            yield name+'_'+subset, model.predict_proba(X.iloc[te][cols])[:, 1]
    if reduced:
        # Remove CF2-B from the full feature set for the ablation model.
        cols = [x for x in active['full'] if x != WEAR[3]]
        model = models()['logistic'].fit(X.iloc[tr][cols], y[tr])
        yield 'logistic_no_cf_b', model.predict_proba(X.iloc[te][cols])[:, 1]

def assess(X, y, tag, tr, te, tables):
    """Populate supplementary tables for one split, including robustness analyses where applicable."""
    sub, actual = X.iloc[te], y[te]
    for label, masks in triggers(sub):
        for name, mask in masks.items():
            tables['operating'].append(dict(split=tag, mode=label, rule=name, **counts(actual, mask)))
    if tag not in ('blocked', 'grouped'):
        return
    joint = dict(triggers(sub))['limit']['both']
    train = X.iloc[tr]
    for col in WEAR:
        observed = sub[col]
        tables['support'].append(dict(split=tag, feature=col, n=len(te),
            above=int((observed > train[col].max()).sum()), below=int((observed < train[col].min()).sum()),
            unique=int(observed.nunique()), adjacent_equal=int((observed.diff() == 0).sum()),
            decreases=int((observed.diff() < 0).sum())))
    methods = dict(fit_scores(X, y, tr, te))
    for col, label in [(WEAR[1], 'tft_b'), (WEAR[3], 'cf_b')]:
        methods[label] = sub[col].to_numpy(dtype=float)
    for name, score in methods.items():
                                                                                    
        summary = evaluate(actual, score)
        tables['ranking'].append(dict(split=tag, method=name, n=len(te),
                                      ap=summary['ap'], auc=summary['auc']))
        for load, k in [('joint', int(joint.sum()))]+[(str(p)+'pct', len(te)*p//100) for p in (10,20,40)]:
            tables['capacity'].append(dict(split=tag, load=load, method=name,
                                           **workload(actual, score, k, joint)))
                                                                                    
    for weighting in ('original', 'unique'):
        def keep(idx):
            """Retain all rows or the first row of each duplicated input, according to the weighting mode."""
            if weighting == 'original':
                return idx
            return idx[~X.iloc[idx].duplicated().to_numpy()]
        t, v = keep(tr), keep(te)
        for name, score in fit_scores(X, y, t, v):
            tables['weighting'].append(dict(split=tag, weighting=weighting, method=name,
                                            n_train=len(t), **evaluate(y[v], score)))

def supplement(path, destination):
    """Generate and publish supplementary result tables without overwriting existing output."""
    if destination.exists():
        raise FileExistsError('Use a new result directory.')
    raw = read_source(path)
    X, y = raw.drop(columns='Y'), raw.Y.to_numpy(dtype=int)
    groups = group_id(X)
    if raw.groupby(groups).Y.nunique().max() > 1:
        raise ValueError('Conflicting group labels: review before reweighting.')
    tables = defaultdict(list)
    assess(X, y, 'overall', None, np.arange(len(y)), tables)
    for split, tr, te, _ in partitions(X, y, groups):
        assess(X, y, split, tr, te, tables)
    for seed in (7, 17, 42, 73, 101):
        fold = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        tr, te = next(fold.split(X, y, groups))
        if np.intersect1d(groups[te], groups[tr]).size:
            raise RuntimeError('Repeated fold leaked inputs.')
        for method, score in fit_scores(X, y, tr, te, reduced=False):
            tables['seeds'].append(dict(seed=seed, method=method, **evaluate(y[te], score)))
    for col, threshold in [(WEAR[3],50000), (WEAR[1],60000)]:
        tables['boundary'].append(dict(feature=col, limit=threshold,
            at_limit=int((X[col] == threshold).sum()), at_warning=int((X[col] == threshold-200).sum()),
            decreases=int((X[col].diff()<0).sum()), adjacent_equal=int((X[col].diff()==0).sum()),
            unique=int(X[col].nunique())))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)/'aggregate'
        stage.mkdir()
        for name, rows in tables.items():
            pd.DataFrame(rows).to_csv(stage/(name+'.csv'), index=False, na_rep='NA',
                                      float_format='%.12g', lineterminator='\n')
        (stage/'source.sha256').write_text(sha256(path.read_bytes()).hexdigest(), encoding='ascii')
        stage.rename(destination)
    print({k:len(v) for k,v in tables.items()})

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        supplement(args.data, args.out)
