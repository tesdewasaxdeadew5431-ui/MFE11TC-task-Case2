                                                                                          
import argparse
import csv
import json
from math import isclose
from pathlib import Path
from verify import check_counts, verify

def check(condition, message):
    if not condition:
        raise ValueError(message)

def crosscheck(primary, extra):
    verify(primary)
    def rows(folder, key):
        with (folder / (key+'.csv')).open(encoding='utf8', newline='') as f:
            return list(csv.DictReader(f))
    digest = json.loads((primary/'audit.json').read_text(encoding='utf8'))['sha256']
    check(digest == (extra/'source.sha256').read_text(encoding='ascii').strip(), 'Source hash mismatch')
    original = {(a['split'], a['model']+'_'+a['features']):a for a in rows(primary, 'metrics')}
    op = rows(extra,'operating')
    rules = {(r['split'],r['mode'],r['rule']):r for r in op}
    check(len(rules) == len(op), 'Duplicate screen entry')
    for r in op:
        check_counts(r)
    for row in rows(primary,'rules'):
        name = {'cf_100':'cf','tft_100':'tf','both_100':'both'}.get(row['model'])
        if name:
            base = rules[row['split'],'strict',name]
            for k in ('tp','fp','tn','fn'):
                check(base[k] == row[k], 'Strict rule mismatch')
    equal = rows(extra,'capacity')
    seen = set()
    methods = {'logistic_full','logistic_wear','logistic_process','logistic_no_cf_b',
               'forest_full','forest_wear','forest_process','cf_b','tft_b'}
    for r in equal:
        check_counts(r)
        key = (r['split'],r['load'],r['method'])
        check(key not in seen, 'Duplicate capacity result')
        seen.add(key)
        joint = rules[r['split'],'limit','both']
        check((r['n'],r['positives']) == (joint['n'],joint['positives']), 'Denominators differ')
        k = int(r['k'])
        expected = {'joint':int(joint['tp'])+int(joint['fp'])}
        expected.update({str(p)+'pct':int(r['n'])*p//100 for p in (10,20,40)})
        check(k == expected[r['load']] == int(r['tp'])+int(r['fp']), 'Review budget mismatch')
        check(int(r['tp_min']) <= int(r['tp']) <= int(r['tp_max']), 'Invalid tie bounds')
        check(int(joint['tp'])+int(r['gain_vs_joint'])-int(r['loss_vs_joint']) == int(r['tp']),
              'Paired positive count mismatch')
    check(seen == {(s,k,m) for s in ('blocked','grouped') for k in ('joint','10pct','20pct','40pct')
                   for m in methods}, 'Incomplete ranking matrix')
    for r in rows(extra,'weighting') + rows(extra,'seeds'):
        check_counts(r)
        if r.get('weighting') == 'original' or r.get('seed') == '42':
            old = original.get((r.get('split','grouped'),r['method']))
            if old:
                for k in ('ap','auc','tp','tn','fp','fn'):
                    check(isclose(float(r[k]),float(old[k]),abs_tol=1e-10), 'Shared metric mismatch')
    print(f'OK: source digest, primary counts, {len(op)} operating screens and {len(equal)} workloads.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('primary',type=Path)
    parser.add_argument('extra',type=Path)
    args = parser.parse_args()
    crosscheck(args.primary,args.extra)
