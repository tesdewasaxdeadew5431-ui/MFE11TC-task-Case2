"""Validate the schema, counts, rates, and required rows in aggregate result files."""

import argparse
import csv
import math
import sys
from pathlib import Path

COUNTS = ('n', 'positives', 'tp', 'fp', 'tn', 'fn')
RATES = ('alert_rate', 'precision', 'recall', 'f1', 'unflagged_rate')
COMMON = ('split', 'model') + COUNTS + RATES
MODELS = ('prior', 'logistic', 'tree', 'forest')
FEATURES = ('full', 'wear', 'process')
PRIMARY = ('grouped', 'blocked')
                                                                     
TOLERANCE = 1e-6

def read_rows(path, required):
    """Yield validated CSV rows with source locations and required columns."""
                                                                            
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        header = [name.strip() for name in next(reader, [])]
        missing = sorted(set(required) - set(header))
        if missing:
            raise ValueError(f'{path.name}: missing columns: {", ".join(missing)}')
        if len(set(header)) != len(header) or '' in header:
            raise ValueError(f'{path.name}: duplicate or empty column name')
        for cells in reader:
            if not cells:
                continue
            where = f'{path.name}:{reader.line_num}'
            if len(cells) != len(header):
                raise ValueError(f'{where}: expected {len(header)} fields, got {len(cells)}')
            yield where, dict(zip(header, (cell.strip() for cell in cells)))

def count(text, name):
    """Parse a nonnegative ASCII integer or raise a descriptive validation error."""
                                                                       
    if not text.isascii() or not text.isdigit():
        raise ValueError(f'{name}: expected a nonnegative integer, got {text!r}')
    return int(text)

def score(row, name, defined):
    """Parse an optional finite probability in [0, 1], accepting NA only when undefined."""
                                                                    
    text = row[name]
    if not defined:
        if text not in ('', 'NA'):
            raise ValueError(f'{name}: expected an empty field or NA, got {text!r}')
        return None
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f'{name}: expected a number, got {text!r}') from None
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f'{name}: expected a finite value in [0, 1], got {text!r}')
    return value

def check_ratio(row, name, numerator, denominator):
    """Check a reported rate against its numerator and denominator within tolerance."""
                                                                               
    actual = score(row, name, denominator != 0)
    if denominator:
        expected = numerator / denominator
        if abs(actual - expected) > TOLERANCE:
            raise ValueError(f'{name}: expected {numerator}/{denominator} '
                             f'({expected:.10g}), got {actual}')

def check_counts(row):
    """Validate confusion counts and derived rates, returning sample size and positives."""
                                                                                  
    n, positives, tp, fp, tn, fn = (count(row[k], k) for k in COUNTS)
    if n == 0 or n != tp + fp + tn + fn:
        raise ValueError('n must be positive and equal tp + fp + tn + fn')
    if positives != tp + fn:
        raise ValueError('positives must equal tp + fn')
    check_ratio(row, 'alert_rate', tp + fp, n)
    check_ratio(row, 'precision', tp, tp + fp)
    check_ratio(row, 'recall', tp, positives)
    check_ratio(row, 'f1', 2 * tp, 2 * tp + fp + fn)
                                                                         
    check_ratio(row, 'unflagged_rate', fn, tn + fn)
    return n, positives

def check_ranking(row, n, positives):
    """Validate average precision and AUC values against class support and model type."""
                                                                         
    both_classes = 0 < positives < n
    if both_classes and row['model'] == 'prior':
        check_ratio(row, 'ap', positives, n)
        check_ratio(row, 'auc', 1, 2)
    else:
        score(row, 'ap', both_classes)
        score(row, 'auc', both_classes)

def verify(directory):
    """Validate metrics and rules tables, including required primary-split rows."""
                                                                                 
    metrics = set()
    rules = set()
    totals = {}
    for filename, keys, columns in (
        ('metrics.csv', metrics, COMMON + ('features', 'ap', 'auc')),
        ('rules.csv', rules, COMMON),
    ):
        for where, row in read_rows(Path(directory) / filename, columns):
            split, model = row['split'], row['model']
            if split in ('', 'NA') or model in ('', 'NA'):
                raise ValueError(f'{where}: split and model are required')
            key = (split, model)
            if filename == 'metrics.csv':
                if model not in MODELS or row['features'] not in FEATURES:
                    raise ValueError(f"{where}: unknown model/features: {model}/{row['features']}")
                key += (row['features'],)
            if key in keys:
                raise ValueError(f'{where}: duplicate key {key}')
            keys.add(key)
            try:
                sample = check_counts(row)
                if filename == 'metrics.csv':
                    check_ranking(row, *sample)
            except ValueError as exc:
                raise ValueError(f'{where} {key}: {exc}') from None
            # Every row for a split must describe the same evaluation population.
            expected = totals.setdefault(split, sample)
            if sample != expected:
                raise ValueError(f'{where} {key}: inconsistent (n, positives): '
                                 f'expected {expected}, got {sample}')

    for split in PRIMARY:
        for model in MODELS:
            required = FEATURES if model in ('logistic', 'forest') else ('full',)
            for features in required:
                if (split, model, features) not in metrics:
                    raise ValueError(f'metrics.csv: missing {split}/{model}/{features}')
        if not any(name == split for name, _ in rules):
            raise ValueError(f'rules.csv: missing rules for {split}')
    return len(metrics), len(rules)

def main(argv=None):
    """Run command-line verification and return a process exit status."""
                                                                               
    parser = argparse.ArgumentParser(description='Verify metrics.csv and rules.csv locally.')
    parser.add_argument('RUN_DIRECTORY', type=Path)
    args = parser.parse_args(argv)
    try:
        metrics, rules = verify(args.RUN_DIRECTORY)
    except (OSError, csv.Error, ValueError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        return 1
    print(f'OK: {metrics} metric rows, {rules} rule rows verified.')
    return 0

if __name__ == '__main__':
    sys.exit(main())
