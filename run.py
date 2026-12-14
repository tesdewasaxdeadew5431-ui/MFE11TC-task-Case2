                                                                  
"""Run the grouped, blocked, and robustness evaluations and verify their aggregate outputs."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from src.design import SEED, WEAR, audit, families, fingerprint, group_id, partitions, read_source
from src.evaluation import counts, equal_load, evaluate, rules
from src.models import diagnostics, models
from verify import verify

def inspect_split(X, y, tr, te, removed):
    """Summarize partition sizes, class balance, range violations, and constant training columns."""
                                                                                  
    train, test = X.iloc[tr], X.iloc[te]
    outside = (test < train.min()) | (test > train.max())
    return dict(train_n=len(tr), train_pos=int(y[tr].sum()), test_n=len(te),
                test_pos=int(y[te].sum()), removed=removed, train_id=fingerprint(tr),
                test_id=fingerprint(te), outside_any=int(outside.any(axis=1).sum()),
                outside_counter=int(outside[WEAR].any(axis=1).sum()),
                dropped=';'.join(train.columns[train.nunique() <= 1]))

def compare_rules(frame, y, split, tables, scores=None):
    """Record rule counts and, when provided, model results matched to each rule's review load."""
                                                                                          
    for rule, flag in rules(frame):
        tables['rules'].append(dict(split=split, model=rule, **counts(y, flag)))
        for name, score in (scores or {}).items():
            matched, tied = equal_load(score, int(flag.sum()))
            tables['matched'].append(dict(split=split, rule=rule, model=name,
                                          cutoff_ties=tied, **counts(y, matched)))

def error_summary(y, score, split, name, frame):
    """Yield confusion-cell summaries for a model at the fixed 0.5 decision threshold."""
                                                                                      
    both = dict(rules(frame))['both_100']
    for positive, alarm, cell in [(1, True, 'TP'), (0, True, 'FP'), (0, False, 'TN'), (1, False, 'FN')]:
        mask = (y == positive) & ((score >= 0.5) == alarm)
        yield dict(split=split, model=name, cell=cell, n=int(mask.sum()),
                   both_share=both[mask].mean() if mask.sum() >= 10 else np.nan,
                   mean_score=score[mask].mean() if mask.sum() >= 10 else np.nan)

def evaluate_split(split, X, y, tr, te, tables):
    """Fit each eligible model family and record metrics, diagnostics, contrasts, and rules."""
    primary = split in ('grouped', 'blocked')
    summaries, scores = {}, {}
    for family, columns in families(X.iloc[tr]).items():
        if not columns:
            if primary:
                raise ValueError('A primary predictor family has no training variation.')
            continue
                                                                                       
        # Project both partitions into one family to measure shared input patterns.
        groups = group_id(X[columns])
        overlap = int(np.isin(groups[te], groups[tr]).sum())
        train, test = X.iloc[tr][columns], X.iloc[te][columns]
        for name, model in models().items():
            if name in ('prior', 'tree') and family != 'full':
                continue
            model.fit(train, y[tr])
            score = model.predict_proba(test)[:, 1]
            values = evaluate(y[te], score)
            summaries[name, family] = values
            tables['metrics'].append(dict(split=split, model=name, features=family,
                                          p=len(columns), projection_overlap=overlap, **values))
            if primary and family == 'full':
                tables['importance'].extend(dict(split=split, **entry) for entry in
                                            diagnostics(name, model, test, y[te]))
                # Keep full-family scores for equal-load comparisons with the joint rule.
                if name in ('logistic', 'forest'):
                    scores[name] = score
                    tables['errors'].extend(error_summary(y[te], score, split, name, X.iloc[te]))
    for name in ('logistic', 'forest'):
        for other in ('process', 'wear'):
            if (name, other) not in summaries:
                continue
            a, b = summaries[name, 'full'], summaries[name, other]
            tables['deltas'].append(dict(split=split, model=name, contrast='full_minus_'+other,
                                         ap=a['ap']-b['ap'], auc=a['auc']-b['auc']))
    if primary:
        compare_rules(X.iloc[te], y[te], split, tables, scores)

def analyse(path, target):
    """Audit the source, evaluate all partitions, write aggregate tables, and verify them."""
    raw = read_source(path)
    X = raw.drop(columns='Y')
    y = raw.Y.to_numpy(dtype=int)
    groups = group_id(X)
    meta = dict(audit(raw, groups), sha256=sha256(path.read_bytes()).hexdigest(), seed=SEED,
                python=platform.python_version(), sklearn=sklearn.__version__,
                numpy=np.__version__, pandas=pd.__version__, decision='score >= 0.5')
    tables = defaultdict(list)
    for i in range(10):
        lo, hi = len(y)*i//10, len(y)*(i+1)//10
        tables['stages'].append(dict(block=i+1, n=hi-lo, positives=int(y[lo:hi].sum()),
                                     prevalence=y[lo:hi].mean()))
    compare_rules(X, y, 'overall', tables)
    for split, tr, te, removed in partitions(X, y, groups):
        if np.intersect1d(tr, te).size:
            raise RuntimeError('Overlapping row indices.')
        ready = len(np.unique(y[tr])) == 2
        if not ready and split in ('grouped', 'blocked'):
            raise ValueError('Primary training partition lacks both classes.')
        tables['splits'].append(dict(split=split, status='fitted' if ready else 'skip_single_class',
                                     **inspect_split(X, y, tr, te, removed)))
        if ready:
            evaluate_split(split, X, y, tr, te, tables)
    for key, rows in tables.items():
        pd.DataFrame(rows).to_csv(target / (key+'.csv'), index=False, na_rep='NA',
                                  float_format='%.12g', lineterminator='\n')
    (target/'audit.json').write_text(json.dumps(meta, indent=2, sort_keys=True), encoding='utf8')
    return verify(target)

def run(path, target):
    """Run the analysis in a temporary directory and publish it only after verification."""
                                                                              
    if target.exists():
        raise FileExistsError('Select a new output directory to preserve old results.')
    if not path.is_file():
        raise FileNotFoundError('Point --data at an authorised local file.')
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as tmp, threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        stage = Path(tmp)/'aggregate'
        stage.mkdir()
        result = analyse(path, stage)
        stage.rename(target)
    return result

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    try:
        nm, nr = run(args.data, args.out)
    except (ValueError, OSError, ConvergenceWarning) as error:
        cli.error(str(error))
    print(f'Passed: {nm} performance rows and {nr} rule rows; aggregate files only.')
