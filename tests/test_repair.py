"""Tests for the post-annealing capacity repair baseline."""

import unittest

import numpy as np

from src.graph_loader import CVRPInstance
from src.repair import repair_capacity


class RepairTests(unittest.TestCase):
    def test_relocates_customer_from_overloaded_route(self):
        instance = CVRPInstance(
            graph=None, depot="D", customers=["A", "B", "C"],
            demands={"A": 15, "B": 15, "C": 10}, vehicle_capacity=25,
            num_vehicles=2,
            dist_matrix=np.array([[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 0, 1], [3, 2, 1, 0]], dtype=float),
            node_list=["D", "A", "B", "C"], coords={},
        )
        decoded = {
            "exactly_once": True, "slot_unique": True,
            "routes": {0: [(0, 0, "A"), (1, 1, "B")], 1: [(0, 2, "C")]},
        }
        repaired = repair_capacity(decoded, instance)
        self.assertIsNotNone(repaired)
        self.assertTrue(all(load <= instance.vehicle_capacity for load in repaired["loads"].values()))
        self.assertEqual(sorted(customer for route in repaired["routes"].values() for customer in route), [0, 1, 2])

    def test_refuses_invalid_non_capacity_solution(self):
        instance = CVRPInstance(None, "D", ["A"], {"A": 1}, 2, 1,
                                np.zeros((2, 2)), ["D", "A"], {})
        self.assertIsNone(repair_capacity({"exactly_once": False, "slot_unique": True, "routes": {0: []}}, instance))


if __name__ == "__main__":
    unittest.main()
