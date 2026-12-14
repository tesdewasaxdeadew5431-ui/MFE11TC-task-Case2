                                                                    
import tempfile
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from src.design import CONSTANT, WEAR, families, group_id, partitions, read_source
from src.evaluation import counts, equal_load, evaluate, rules
from run import run

class DesignTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.x = pd.DataFrame(rng.integers(0, 70000, (100, 23)),
                              columns=WEAR+[CONSTANT]+[f'x{i}' for i in range(18)])
        self.x[CONSTANT] = 1
        self.y = np.arange(100) % 2

    def test_group_and_purge(self):
        self.x.iloc[99] = self.x.iloc[0]                                 
        g = group_id(self.x)
        self.assertEqual(g[99], g[0])
        splits = {s: (a,b,n) for s,a,b,n in partitions(self.x, self.y, g)}
        self.assertEqual(splits['purged'][2], 1)
        self.assertTrue(np.array_equal(splits['blocked'][1], np.arange(80, 100)))
        for s, (a,b,_) in splits.items():
            if s != 'blocked':
                self.assertFalse(set(g[a]) & set(g[b]))
            if s.startswith('window'):
                self.assertLess(max(b), 80)

    def test_train_only_constant(self):
        self.x.loc[99, CONSTANT] = 9
        self.assertEqual([len(t) for t in families(self.x.iloc[:80]).values()], [22,4,18])

    def test_invalid_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp)/'mock.csv'
            for x in (self.x, self.x.assign(Y=2), self.x.assign(Y=self.y, extra=1),
                      self.x.assign(Y=self.y, x1=np.nan)):
                x.to_csv(f, index=False)
                with self.assertRaises(ValueError):
                    read_source(f)
            with self.assertRaises(FileExistsError):
                run(f, Path(tmp))

    def test_strict_rule(self):
        self.x.loc[:1, WEAR[3]] = [50000,50001]
        self.x.loc[:1, WEAR[1]] = [60001,60001]
        self.assertEqual(dict(rules(self.x))['both_100'][:2].tolist(), [False,True])

    def test_ties_and_undefined(self):
        flag, ties = equal_load(np.array([.8,.8,.2]), 1)
        self.assertEqual((flag.tolist(),ties), ([True,False,False],2))
        self.assertTrue(np.isnan(counts([1,0], [0,0])['precision']))
        result = evaluate([1,1], np.array([.5,.2]))
        self.assertTrue(np.isnan(result['ap']))
        self.assertEqual(result['tp'], 1)
