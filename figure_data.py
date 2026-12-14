                                                                              
"""Extract verified summary data for the three-panel results figure."""

import argparse
import csv
import json
from pathlib import Path
from verify import verify

def extract(folder):
    """Extract stage rates, blocked-split AP values, and equal-load true-positive counts."""
    verify(folder)
    def rows(name):
        """Read one named CSV table from the verified result folder."""
        with (folder/(name+'.csv')).open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))
    stages = rows('stages')
    rates = [int(x['positives'])/int(x['n']) for x in stages]
    blocked = [r for r in rows('metrics') if r['split']=='blocked']
    aps = {name: [float(next(x['ap'] for x in blocked if x['model']==name and x['features']==f))
                  for f in ('full','wear','process')] for name in ('logistic','forest')}
    rule = next(x for x in rows('rules') if x['split']=='blocked' and x['model']=='both_100')
    others = [r for r in rows('matched') if r['split']=='blocked' and r['rule']=='both_100']
    # Compare the joint rule with models given exactly the same number of reviews.
    matched = [rule]+[next(x for x in others if x['model']==name) for name in ('logistic','forest')]
    k = int(rule['tp'])+int(rule['fp'])
    if any(int(x['tp'])+int(x['fp']) != k for x in matched):
        raise ValueError('Mismatched workloads.')
    return dict(rates=rates, ap=aps, k=k, n=int(rule['n']), pos=int(rule['positives']),
                tp=[int(x['tp']) for x in matched])

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    data = extract(args.folder)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open('x', encoding='utf8') as f:
        json.dump(data, f, allow_nan=False)
