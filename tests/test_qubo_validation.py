"""Regression tests for strict decoding of QUBO assignments."""

import unittest

import numpy as np

from src.graph_loader import CVRPInstance
from src.qubo_builder import build_cvrp_qubo


class StrictDecoderTests(unittest.TestCase):
    def setUp(self):
        self.instance = CVRPInstance(
            graph=None, depot="D", customers=["A", "B"],
            demands={"A": 10, "B": 10}, vehicle_capacity=20,
            num_vehicles=1,
            dist_matrix=np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float),
            node_list=["D", "A", "B"], coords={},
        )
        self.qubo = build_cvrp_qubo(self.instance, max_steps_per_vehicle=2)

    def test_exact_once_assignment_is_feasible(self):
        assignment = np.zeros(self.qubo.num_vars)
        assignment[self.qubo.var_idx(0, 0, 0)] = 1
        assignment[self.qubo.var_idx(1, 0, 1)] = 1
        decoded = self.qubo.decode_solution(assignment)
        self.assertTrue(decoded["feasible"])
        self.assertTrue(decoded["exactly_once"])
        self.assertTrue(decoded["slot_unique"])

    def test_duplicate_customer_is_not_feasible(self):
        assignment = np.zeros(self.qubo.num_vars)
        assignment[self.qubo.var_idx(0, 0, 0)] = 1
        assignment[self.qubo.var_idx(0, 0, 1)] = 1
        assignment[self.qubo.var_idx(1, 0, 1)] = 1
        decoded = self.qubo.decode_solution(assignment)
        self.assertFalse(decoded["feasible"])
        self.assertFalse(decoded["exactly_once"])
        self.assertFalse(decoded["slot_unique"])

    def test_capacity_slack_penalizes_only_overload(self):
        capacity_instance = CVRPInstance(
            graph=None, depot="D", customers=["A", "B"],
            demands={"A": 10, "B": 15}, vehicle_capacity=20,
            num_vehicles=1,
            dist_matrix=np.zeros((3, 3)), node_list=["D", "A", "B"], coords={},
        )
        capacity_qubo = build_cvrp_qubo(
            capacity_instance, max_steps_per_vehicle=2,
            lambda_visit=0, lambda_slot=0, lambda_capacity=1, dist_scale=0,
        )
        # Vehicle 0 serves A (load 10) and selects slack 10, satisfying
        # load + slack = capacity.  A load of 25 cannot satisfy the equality.
        one_customer = np.zeros(capacity_qubo.num_vars)
        one_customer[capacity_qubo.var_idx(0, 0, 0)] = 1
        # Capacity 20 is encoded by bounded binary weights (1, 2, 4, 8, 5).
        for bit, weight in enumerate(capacity_qubo.slack_weights):
            if weight in (8, 2):
                one_customer[capacity_qubo.slack_idx(0, bit)] = 1
        overload = one_customer.copy()
        overload[capacity_qubo.var_idx(1, 0, 1)] = 1
        # Any positive slack only worsens the overload, so remove it.
        overload[capacity_qubo.num_assignment_vars:] = 0
        # Capacity contribution is reflected in total QUBO energy.  The
        # overloaded route necessarily has a strictly worse capacity minimum.
        self.assertLess(one_customer @ capacity_qubo.Q @ one_customer,
                        overload @ capacity_qubo.Q @ overload)

    def test_integral_float_capacity_does_not_add_redundant_slack_bits(self):
        instance = CVRPInstance(
            graph=None, depot="D", customers=["A"], demands={"A": 10.0},
            vehicle_capacity=60.0, num_vehicles=1,
            dist_matrix=np.zeros((2, 2)), node_list=["D", "A"], coords={},
        )
        qubo = build_cvrp_qubo(instance, max_steps_per_vehicle=1)
        self.assertEqual(qubo.capacity_scale, 1)
        self.assertEqual(qubo.slack_weights, (1, 2, 4, 8, 16, 29))


if __name__ == "__main__":
    unittest.main()
