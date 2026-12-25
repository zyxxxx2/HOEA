import csv
import unittest
from pathlib import Path

import numpy as np

from demo import arrivals, router
from hoea.calibration import calibrate, ext_curves, ridge, apply, DEPTHS
from hoea.policy import Policy, Clock

CONFIG = dict(lower=.001, upper=.1, scale=1.)


class PolicyTests(unittest.TestCase):
    def test_frozen_choices(self):
        specs = ext_curves(CONFIG)
        self.assertEqual(len(specs), 56)
        with (Path(__file__).resolve().parents[1] / 'policies.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 72)
        for row in rows:
            self.assertIn(int(row['k_fixed']), DEPTHS)
            self.assertEqual(row['probe_dynamic'], '1')
            for key in ['price_fixed', 'price_dynamic']:
                self.assertIn(row[key], specs)

    def test_stream(self):
        for kwargs in [dict(depth=2), dict(router=router())]:
            p = Policy(10, Clock(**CONFIG), **kwargs)
            ts = [p.step(*args) for args in arrivals()]
            self.assertEqual(ts[0]['read'], [2] if 'depth' in kwargs else [1, 2])
            self.assertEqual(ts[-1]['read'], [])
            self.assertLessEqual(p.ledger.spent, 10)
            self.assertFalse(p.ledger.pending)

    def test_menu_and_empty_fallback(self):
        item, gains = next(arrivals())
        menu = item['paid']['2']['contexts']
        menu.append(dict(menu[1], m=3))
        gains[2] = {1: -1., 3: 100.}
        t = Policy(10, Clock(**CONFIG), depth=2).step(item, gains)
        self.assertEqual(t['m'], 0)
        self.assertGreater(float(t['spent']), 0)

    def test_fit(self):
        x = np.array([[0.], [1.], [2.]])
        y = np.array([0., .5, 1.])
        pred = apply(x, ridge(x, y, np.array([0, 0, 1])))
        self.assertTrue(np.all(np.diff(pred) > 0))

    def test_search(self):
        calls = []
        def evaluate(k, clock):
            calls.append(k)
            return [(.6, 2), (.6, 2)] if k == 4 else [(.4, 1), (.9, 1)]
        self.assertEqual(calibrate(CONFIG, evaluate, dynamic=False)['depth'], 4)
        self.assertEqual(len(calls), 336)
        calls.clear()
        calibrate(CONFIG, evaluate, dynamic=True)
        self.assertEqual(calls, [None]*56)
