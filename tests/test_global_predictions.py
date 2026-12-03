import unittest

import numpy as np

from scripts.visualize_global_predictions import (
    make_coverage_masks,
    make_mosaic,
)


class GlobalPredictionsTest(unittest.TestCase):
    def setUp(self):
        values = np.stack(
            [np.full((100, 100), 0.4), np.full((100, 100), 0.8)]
        ).astype(np.float32)
        self.sample = {"trav": values, "pose": np.array([0.0, 0.0, 0.0])}

    def test_identity_pose_preserves_all_local_map_cells(self):
        mean_map, _, coverage, _, _ = make_mosaic([self.sample], 0.1)

        self.assertEqual(coverage.shape, (100, 100))
        self.assertTrue(coverage.all())
        np.testing.assert_allclose(mean_map[0], 0.4)
        np.testing.assert_allclose(mean_map[1], 0.8)

    def test_rotated_pose_preserves_all_local_map_cells(self):
        rotated = {
            "trav": self.sample["trav"],
            "pose": np.array([2.0, -1.0, np.pi / 2.0]),
        }

        _, _, coverage, _, _ = make_mosaic([rotated], 0.1)

        self.assertEqual(int(coverage.sum()), 10000)

    def test_prediction_coverage_splits_into_visited_and_unvisited(self):
        coverage = np.ones((100, 100), dtype=bool)
        poses = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        extent = np.array([-5.0, 5.0, -5.0, 5.0])

        visited, unvisited = make_coverage_masks(
            poses, coverage, extent, 0.1, 0.2
        )

        self.assertTrue(visited.any())
        self.assertTrue(unvisited.any())
        self.assertFalse(np.any(visited & unvisited))
        self.assertTrue(np.all(visited | unvisited))


if __name__ == "__main__":
    unittest.main()