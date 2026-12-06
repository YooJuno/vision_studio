"""Check that the C++ engine preserves the existing tracking and map contracts."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import studio_native_kernels as native
from studio_mapping import astar_path, build_occupancy
from studio_vision_tools import Tracker2D
from test_vision_tools import detection


@unittest.skipUnless(native.LIBRARY is not None, "CMake's native kernel library is required")
class NativeAlgorithms(unittest.TestCase):
    def test_tracker_matches_reference_through_gating_and_occlusion(self):
        def sequence(method):
            tracker = Tracker2D(method)
            output = []
            for i in range(20):
                cars = [detection(30 + i * 4), detection(220 - i * 3)]
                if 7 <= i <= 9:
                    cars.pop(1)
                entities = [*cars, detection(160 - i, class_name="person")]
                if i % 2:
                    entities.reverse()
                output.append(tracker.update(entities, 1317042272345323776 + i * 83_000_000))
            return output

        for method in ("iou", "kalman_iou"):
            cpp = sequence(method)
            with patch.object(native, "LIBRARY", None):
                reference = sequence(method)
            for (actual, info), (expected, _) in zip(cpp, reference):
                self.assertEqual(info["association_backend"], "cpp")
                self.assertEqual([(t["track_id"], t["status"]) for t in actual],
                                 [(t["track_id"], t["status"]) for t in expected])
                for a, b in zip(actual, expected):
                    np.testing.assert_allclose(a["bbox_xyxy"], b["bbox_xyxy"], atol=1e-9)
                    np.testing.assert_allclose(a["velocity_px_s"], b["velocity_px_s"], atol=1e-9)

    def test_mapping_and_planning_match_reference_cost_and_budget(self):
        scans = [([0., 0., 1.], [[2., 0., 1.], [3., 0., 0.], [0., 2., 0.], [-2., -3., 0.]])]
        options = {"gravity_aligned": True, "floor_z_m": 0., "resolution_m": .2}
        actual = build_occupancy(scans, **options)
        self.assertEqual(actual["ray_backend"], "cpp")
        with patch.object(native, "LIBRARY", None):
            expected = build_occupancy(scans, **options)
        self.assertEqual(actual["data"], expected["data"])

        cells = np.zeros((35, 40), np.int8)
        cells[2:27, 15] = 100
        cells[25:32, 25] = -1
        grid = {"units": "meters", "gravity_aligned": True, "frame_id": "map", "width": 40,
                "height": 35, "origin": [0., 0., 0.], "resolution_m": .25,
                "data": cells.ravel().tolist()}
        for budget, status in [(2000, "planned"), (2, "budget_exceeded")]:
            cpp = astar_path(grid, [1.25, 4.], [9., 4.], max_expansions=budget)
            with patch.object(native, "LIBRARY", None):
                reference = astar_path(grid, [1.25, 4.], [9., 4.], max_expansions=budget)
            self.assertEqual(cpp["search_backend"], "cpp")
            self.assertEqual(cpp["status"], status)
            self.assertEqual(cpp["status"], reference["status"])
            if status == "planned":
                self.assertAlmostEqual(cpp["length_m"], reference["length_m"])
