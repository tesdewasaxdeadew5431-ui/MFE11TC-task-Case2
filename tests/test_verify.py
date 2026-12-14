                                                                     

import csv
import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import verify

                                                                             
BASE = dict(n=20, positives=5, tp=3, fp=5, tn=10, fn=2,
            alert_rate=0.4, precision=0.375, recall=0.6, f1=0.461538,
            unflagged_rate=0.166667)
NO_ALERTS = dict(n=20, positives=5, tp=0, fp=0, tn=15, fn=5,
                 alert_rate=0, precision='NA', recall=0, f1=0,
                 unflagged_rate=0.25)

def encode(rows):
                                                                                   
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8')

class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.metrics = []
        self.rules = []
        for split in ('grouped', 'blocked'):
            for model in ('prior', 'logistic', 'tree', 'forest'):
                features = ('full',) if model in ('tree', 'prior') else ('full', 'wear', 'process')
                for feature in features:
                    prior = model == 'prior'
                    self.metrics.append(dict(NO_ALERTS if prior else BASE,
                                             split=split, model=model, features=feature,
                                             ap=0.25 if prior else 0.59,
                                             auc=0.5 if prior else 0.71))
            self.rules.append(dict(BASE, split=split, model='threshold, α'))
        self.metrics.append(dict(BASE, split='extra', model='forest',
                                 features='full', ap=0.48, auc=0.81))
        self.rules.append(dict(BASE, split='overall', model='threshold, α'))

    def run_cli(self, **overrides):
        files = {'metrics.csv': encode(self.metrics), 'rules.csv': encode(self.rules)}
        files.update(overrides)

        def open_table(path, *, encoding, newline):
            self.assertEqual(path.parent, Path('synthetic'))
            data = files[path.name]
            if data is None:
                raise FileNotFoundError(path.name)
            return io.TextIOWrapper(io.BytesIO(data), encoding=encoding, newline=newline)

        out, err = io.StringIO(), io.StringIO()
        with patch.object(Path, 'open', autospec=True, side_effect=open_table), \
                redirect_stdout(out), redirect_stderr(err):
            status = verify.main(['synthetic'])
        return status, out.getvalue(), err.getvalue()

    def assert_invalid(self, reason, **overrides):
        status, out, err = self.run_cli(**overrides)
        self.assertEqual(status, 1)
        self.assertEqual(out, '')
        self.assertIn(reason, err)

    def test_primary_and_partial_auxiliary_splits(self):
        status, out, err = self.run_cli()
        self.assertEqual(status, 0, err)
        self.assertIn('17 metric rows, 3 rule rows', out)

    def test_all_alerts_and_single_class(self):
        self.rules[-1].update(tp=5, fp=15, tn=0, fn=0, alert_rate=1,
                              precision=0.25, recall=1, f1=0.4, unflagged_rate='')
        self.metrics[-1].update(positives=0, tp=0, fp=0, tn=20, fn=0,
                                alert_rate=0, precision='', recall='NA', f1='',
                                unflagged_rate=0, ap='NA', auc='')
        status, _, err = self.run_cli()
        self.assertEqual(status, 0, err)
        self.rules[-1]['unflagged_rate'] = 0
        self.assert_invalid('unflagged_rate')

    def test_zero_denominator_is_not_zero(self):
        self.metrics[0]['precision'] = 0
        self.assert_invalid('precision')

    def test_wrong_rates_and_counts(self):
        for field, value in [('n', 21), ('positives', 4), ('tp', '3.1'),
                             ('fp', -1), ('tn', 'NA'), ('fn', ''),
                             ('alert_rate', 0.5), ('precision', ''), ('recall', 'NA'),
                             ('f1', 0.5), ('unflagged_rate', 0.6)]:
            with self.subTest(field=field):
                self.rules[0] = dict(BASE, split='grouped', model='test')
                self.rules[0][field] = value
                self.assert_invalid(field)

    def test_invalid_scores_and_prior(self):
        for index, field, value in [(0, 'ap', 0.5), (0, 'auc', 0.25),
                                    (1, 'ap', 'NaN'), (1, 'auc', 'inf'),
                                    (1, 'ap', 'NA'), (1, 'auc', 1.1),
                                    (1, 'recall', -0.1)]:
            with self.subTest(field=field, value=value):
                row = self.metrics[index]
                with patch.dict(row, {field: value}):
                    self.assert_invalid(field)

    def test_shared_split_population(self):
        for n, positives in [(21, 5), (20, 4)]:
            with self.subTest(n=n, positives=positives):
                self.rules[0].update(NO_ALERTS)
                self.rules[0].update(n=n, positives=positives, fn=positives,
                                     tn=n - positives, unflagged_rate=positives / n)
                self.assert_invalid('inconsistent')

    def test_duplicate_keys(self):
        for rows in (self.rules, self.metrics):
            rows.append(rows[0].copy())
            self.assert_invalid('duplicate key')
            rows.pop()

    def test_required_primary_rows(self):
        for index in range(16):
            with self.subTest(index=index):
                row = self.metrics.pop(index)
                self.assert_invalid('missing')
                self.metrics.insert(index, row)
        self.rules.pop(1)
        self.assert_invalid('blocked')

    def test_invalid_identifiers(self):
        for field, value in [('model', 'other'), ('features', 'all'), ('split', '')]:
            with patch.dict(self.metrics[-1], {field: value}):
                self.assert_invalid('metrics.csv')
        self.rules[-1]['model'] = 'NA'
        self.assert_invalid('rules.csv')

    def test_input_errors(self):
        data = encode(self.metrics)
        for bad, reason in [(None, 'metrics.csv'), (b'\xff', 'decode'),
                            (b'split,model\n', 'missing columns'),
                            (data.replace(b'n,', b'n,n,', 1), 'duplicate'),
                            (data + b'too,few\n', 'fields')]:
            with self.subTest(reason=reason):
                self.assert_invalid(reason, **{'metrics.csv': bad})

if __name__ == '__main__':
    unittest.main()
