"""Tests for the native-constraint Ising model (no token, nothing is sent)."""

import itertools
import unittest

import numpy as np

try:
    from amplify import AmplifyAEClient, solve
    from src.ising_model import build_model
except ImportError:  # amplify is an optional dependency (requirements-ising.txt)
    solve = None


def tiny(weight=2.0):
    rng = np.random.default_rng(0)
    dist = rng.uniform(100, 900, (5, 5))              # directed, like a road network
    np.fill_diagonal(dist, 0.0)
    return build_model(dist, [3, 2, 2, 1], 5, 2, max_stops=3, weight=weight)


def mapping(model, values):
    return {model.x[t, u, k].variables[0]: int(values[t, u, k])
            for t in range(model.T) for u in range(model.N + 1) for k in range(model.K)}


def energy(terms, bits):
    return sum(c * np.prod([bits[i] for i in key]) for key, c in terms.items())


@unittest.skipIf(solve is None, "amplify is not installed")
class IsingModelTests(unittest.TestCase):
    feasible = ([[1, 4], [2, 3]], [[4, 1], [3, 2]], [[2, 1], [3, 4]], [[1, 2], [4, 3]])
    overloaded = ([[1, 2, 3], [4]], [[1, 2, 4], [3]])

    def test_objective_is_driven_distance_and_constraints_hold(self):
        model = tiny()
        terms = model.model.objective.as_dict()
        for routes in self.feasible:
            values = model.encode(routes)
            self.assertTrue(all(c.is_satisfied(mapping(model, values)) for c in model.model.constraints), routes)
            self.assertAlmostEqual(energy(terms, values.ravel()) * model.scale, model.route_length(routes), places=6)
            decoded = model.decode(values)
            self.assertTrue(decoded["feasible"] and decoded["model_satisfied"])
            self.assertAlmostEqual(decoded["total_distance"], model.route_length(routes), places=6)

    def test_violations_are_detected(self):
        model = tiny()
        for routes in (*self.overloaded, [[1, 1], [2, 3]], [[1], [2, 3]]):
            values = model.encode(routes)
            self.assertFalse(all(c.is_satisfied(mapping(model, values)) for c in model.model.constraints), routes)
            self.assertFalse(model.decode(values)["feasible"])

    def test_sdk_qubo_energy_matches_objective_after_slack_minimisation(self):
        model = tiny()
        Q, constant = model.to_qubo()
        n, slack = model.num_logical, Q.shape[0] - model.num_logical
        self.assertTrue(0 < slack <= 12)
        completions = np.array(list(itertools.product([0, 1], repeat=slack)))

        def minimum(routes):
            x = model.encode(routes).ravel().astype(float)
            full = np.hstack([np.tile(x, (len(completions), 1)), completions])
            return (np.einsum("ij,jk,ik->i", full, Q, full) + constant).min()

        for routes in self.feasible:
            self.assertAlmostEqual(minimum(routes) * model.scale, model.route_length(routes), places=6)
        for routes in self.overloaded:
            self.assertGreater(minimum(routes) * model.scale, model.route_length(routes) + 1e-6)

    def test_ae_constraint_mode_sends_no_slack_bits(self):
        model = tiny(weight=None)
        client = AmplifyAEClient()
        native = solve(model.model, client, dry_run=True).intermediate.num_variables
        client.solver = "Qubo"
        qubo = solve(model.model, client, dry_run=True).intermediate.num_variables
        self.assertEqual(native, model.num_logical)
        self.assertGreater(qubo, native)


if __name__ == "__main__":
    unittest.main()
