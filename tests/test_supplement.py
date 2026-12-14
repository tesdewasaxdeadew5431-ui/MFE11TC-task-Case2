                                                                             
import unittest
import numpy as np
import pandas as pd
from src.design import WEAR
from supplement import triggers, workload

class SupplementTest(unittest.TestCase):
    def test_boundary(self):
        x = pd.DataFrame({WEAR[3]: [49800, 50000, 49999], WEAR[1]: [59799, 60000, 61000]})
        masks = dict(triggers(x))
        self.assertEqual(list(masks['warning']['cf']), [True]*3)
        self.assertEqual(list(masks['limit']['both']), [False, True, False])
        self.assertEqual(list(masks['limit']['either']), [False, True, True])
        self.assertFalse(masks['strict']['both'].any())

    def test_tie_bounds(self):
        y = np.array([1,0,1,0,1]); s = np.array([5,4,4,4,1], dtype=float)
        row = workload(y, s, 2, np.array([False,False,True,False,True]))
        self.assertEqual((row['tp_min'],row['tp'],row['tp_max']), (1,1,2))
        self.assertEqual((row['gain_vs_joint'],row['loss_vs_joint']), (1,2))

    def test_extreme_budgets(self):
        for k in (0,4):
            y = np.array([1,0,1,0]); ref = np.ones(4, dtype=bool)
            z = workload(y, np.ones(4), k, ref)
            self.assertEqual(z['tp_min'], k//2)
            self.assertEqual(z['tp_max'], k//2)

    def test_forced_positive_tie(self):
        r = workload(np.array([1,0,1,1]), np.ones(4), 3, np.zeros(4, dtype=bool))
        self.assertEqual((r['tp_min'],r['tp_max']), (2,3))
