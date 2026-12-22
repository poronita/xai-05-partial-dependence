"""Sanity checks. Run with: python -m unittest -v"""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from experiment import *


class Checks(unittest.TestCase):
    def test_pdp_of_linear_model_is_linear(self):
        X = np.random.default_rng(0).normal(size=(200, 2))
        out = partial_dependence(lambda Z: 2 * Z[:, 0], X, 0, [0.0, 1.0])
        np.testing.assert_allclose(out, [0.0, 2.0])

    def test_run_gives_a_finite_table(self):
        table, _ = run()
        self.assertGreater(len(table), 0)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(numbers).all())


if __name__ == "__main__":
    unittest.main()
