import unittest

import numpy as np

from wayfaster.control.traversability_mpc import MPCConfig, TraversabilityMPC


class TraversabilityMPCTest(unittest.TestCase):
    def setUp(self):
        self.controller = TraversabilityMPC(
            MPCConfig(
                dt=0.1,
                horizon=5,
                num_samples=16,
                linear_velocity_std=0.0,
                angular_velocity_std=0.0,
                max_linear_velocity=0.5,
                max_angular_velocity=1.0,
                random_seed=7,
            )
        )

    def test_map_sampling_matches_wayfaster_origin(self):
        traversability_map = np.ones((2, 100, 100), dtype=np.float64)
        traversability_map[0, 80, 50] = 0.25
        traversability_map[1, 80, 50] = 0.75

        values, valid = self.controller.sample_traversability(
            traversability_map,
            np.array([[0.0, 0.0]]),
        )

        self.assertTrue(valid[0])
        np.testing.assert_allclose(values[0], [0.25, 0.75])

    def test_select_action_returns_reference_first_command(self):
        traversability_map = np.ones((2, 100, 100), dtype=np.float64)
        reference_states = np.zeros((6, 3), dtype=np.float64)
        reference_states[:, 0] = np.arange(6) * 0.04

        command = self.controller.select_action(
            traversability_map,
            current_state=np.zeros(3),
            reference_states=reference_states,
        )

        self.assertAlmostEqual(command.linear_velocity, 0.4, places=6)
        self.assertAlmostEqual(command.angular_velocity, 0.0, places=6)
        self.assertEqual(command.predicted_states.shape, (6, 3))
        self.assertEqual(command.predicted_controls.shape, (5, 2))


if __name__ == "__main__":
    unittest.main()
