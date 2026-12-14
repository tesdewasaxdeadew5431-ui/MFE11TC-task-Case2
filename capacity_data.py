                                                                      
"""Extract verified capacity and weighting data for the supplementary figure."""

import argparse
import csv
import json
from pathlib import Path

def panel_data(folder):
    """Extract blocked-split review budgets, true positives, and AP contrasts for plotting."""
    def get(name):
        """Read blocked-split rows from one named capacity or weighting table."""
        with (folder / (name + '.csv')).open(encoding='utf-8') as f:
            return [r for r in csv.DictReader(f) if r['split'] == 'blocked']
    loads = ['10pct', '20pct', '40pct', 'joint']
    methods = ['logistic_wear', 'tft_b', 'logistic_full', 'forest_full']
    c = {(r['method'], r['load']): r for r in get('capacity')}
    w = {(r['method'], r['weighting']): float(r['ap']) for r in get('weighting')}
    # Positive deltas favour the full logistic model over each reduced feature set.
    contrasts = [[w['logistic_full', s]-w[model, s] for s in ('original', 'unique')]
                 for model in ['logistic_process', 'logistic_wear', 'logistic_no_cf_b']]
    return dict(k=[int(c[methods[0], t]['k']) for t in loads],
                tp=[[int(c[m, t]['tp']) for t in loads] for m in methods],
                deltas=contrasts)

if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('output', type=Path)
    args = cli.parse_args()
    result = panel_data(args.folder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf-8') as fh:
        json.dump(result, fh, allow_nan=False)
