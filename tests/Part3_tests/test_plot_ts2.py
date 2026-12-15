"""Plot-data checks; no simulations are run."""
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "post_processing_utilities" / "part3"))
import plot_ts2


class TS2PlotDataTests(unittest.TestCase):
    def test_requested_snapshot_times(self):
        expected = {
            "T5": [1.0], "T11": [0.2], "T12": [0.5, 1.0, 1.5, 2.0],
            "T15": [1.8], "T17": [0.0625, 0.125, 0.1875, 0.25],
            "T18": [1.5, 3.0], "T19": [0.25, 0.5, 0.75, 1.0],
        }
        for name, times in expected.items():
            with self.subTest(case=name):
                np.testing.assert_allclose(plot_ts2.snapshot_times(name), times)

    def test_snapshot_selection_does_not_substitute_nearby_times(self):
        self.assertEqual(plot_ts2.snapshot_indices("T12", np.array([0., .49, 1., 1.5, 2.])),
                         [None, 2, 3, 4])
        self.assertEqual(plot_ts2.snapshot_indices("T19", np.array([0., .25, .5, .75, 1.])), [1, 2, 3, 4])

    def test_t12_snapshot_grid_is_3d_with_shared_color_and_height_scales(self):
        xs, ys = np.meshgrid(np.linspace(0, 50, 5), np.linspace(0, 50, 5))
        x = np.array([xs.ravel(), ys.ravel()])
        profile = 1 + np.exp(-((x[0] - 25)**2 + (x[1] - 25)**2) / 100)
        values = np.array([factor * profile for factor in (0., 1., 2., 3., 4.)])
        run = dict(n=5, x=x, t=np.array([0., .5, 1., 1.5, 2.]), values=values)
        figures = []
        with patch.object(plot_ts2, "savefig", side_effect=lambda fig, *args: figures.append(fig)):
            plot_ts2.fields_2d("T12", run, Path("unused"))
        fig, = figures
        try:
            axes = [ax for ax in fig.axes if ax.name == "3d"]
            self.assertEqual(len(axes), 4)
            self.assertEqual([ax.get_title() for ax in axes], ["t = 0.5", "t = 1", "t = 1.5", "t = 2"])
            for ax in axes:
                surface = ax.collections[0]
                self.assertEqual(surface.cmap.name, "viridis")
                np.testing.assert_allclose(surface.get_clim(), [values[1:].min(), values[1:].max()])
                np.testing.assert_allclose(ax.get_zlim(), axes[0].get_zlim())
        finally:
            plot_ts2.plt.close(fig)

    def test_legacy_cache_uses_final_time_only(self):
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder) / "T15_n000020.npz", n=20,
                     x=np.array([[0.0, 1.0]]), Q=np.array([[2.0, 3.0]]),
                     t=[0.0, 0.9, 1.8], settings=json.dumps(plot_ts2.study.SETTINGS, sort_keys=True))
            run, = plot_ts2.read_refinement("T15", Path(folder))
        np.testing.assert_array_equal(run["t"], [1.8])
        np.testing.assert_array_equal(run["values"], [[2.0, 3.0]])
        self.assertIsNone(run["velocity"])

    def test_new_cache_reads_snapshot_history_and_physical_depth(self):
        with tempfile.TemporaryDirectory() as folder:
            np.savez(Path(folder) / "T12_n000020.npz", n=20,
                     x=np.array([[0.0, 1.0], [0.0, 1.0]]),
                     plot_t=[0.0, 2.0], plot_rho=np.array([[9.8, 19.6], [29.4, 39.2]]),
                     settings=json.dumps(plot_ts2.study.SETTINGS, sort_keys=True))
            run, = plot_ts2.read_refinement("T12", Path(folder))
        np.testing.assert_array_equal(run["t"], [0.0, 2.0])
        np.testing.assert_allclose(run["values"], [[1.0, 2.0], [3.0, 4.0]])

    def test_strict_plotting_fails_for_missing_data_without_explicit_cases(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(sys, "argv", ["plot_ts2.py", "--require-complete",
                                           "--data-dir", folder, "--output-dir", folder]):
                self.assertEqual(plot_ts2.main(), 1)

    def test_plot_mesh_filter_excludes_cached_extra_levels(self):
        with tempfile.TemporaryDirectory() as folder:
            for n in (200, 400, 6400):
                np.savez(Path(folder) / f"T11_n{n:06d}.npz", n=n,
                         x=np.array([[0.0, 1.0]]), Q=np.array([[9.812, 9.812]]),
                         t=[0.0, 0.2], settings=json.dumps(plot_ts2.study.SETTINGS, sort_keys=True))
            runs = plot_ts2.read_refinement("T11", Path(folder), [200, 400])
            self.assertEqual([run["n"] for run in runs], [200, 400])

    def test_times_match_part2_for_every_case(self):
        for name, config in plot_ts2.study.cases.TS2.items():
            np.testing.assert_allclose(plot_ts2.snapshot_times(name), config[2])

    def test_grid_mapping_masks_missing_cells(self):
        xs, ys, grid = plot_ts2.to_grid(
            np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0]]), np.array([4.0, 3.0, 1.0]))
        np.testing.assert_array_equal(xs, [0.0, 1.0])
        np.testing.assert_array_equal(ys, [0.0, 1.0])
        self.assertTrue(grid.mask[0, 1])
        self.assertEqual(grid[1, 1], 4.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
