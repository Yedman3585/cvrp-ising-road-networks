"""Invariant tests for the optional accelerated SQA backend."""

import unittest

import numpy as np

from src.solvers.sa_solver import compute_energy

try:
    from src.solvers.sqa_fast import HAS_NUMBA, sqa_solve_fast
except ImportError:
    HAS_NUMBA = False


@unittest.skipUnless(HAS_NUMBA, "Numba is optional until installed")
class FastSQATests(unittest.TestCase):
    def test_reported_energy_matches_qubo_energy(self):
        rng = np.random.RandomState(7)
        upper = np.triu(rng.normal(size=(8, 8)))
        result = sqa_solve_fast(upper, n_sweeps=20, n_trotter=3, seed=11)
        self.assertAlmostEqual(result.best_energy, compute_energy(upper, result.best_x), places=8)
        self.assertEqual(result.best_x.shape, (8,))


if __name__ == "__main__":
    unittest.main()
