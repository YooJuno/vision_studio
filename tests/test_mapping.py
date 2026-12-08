import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from studio_mapping import VoxelCloud, astar_path, build_occupancy, export_nav2, grid_array, write_ply


def grid(data, resolution=1.):
    value = np.asarray(data, int)
    return {"units": "meters", "frame_id": "map", "gravity_aligned": True,
            "width": value.shape[1], "height": value.shape[0], "resolution_m": resolution,
            "origin": [0., 0., 0.], "data": value.ravel().tolist()}


def value_at(result, x, y):
    column, row = np.floor((np.array([x, y]) - result["origin"][:2]) / result["resolution_m"]).astype(int)
    return grid_array(result)[row, column]


class MappingTests(unittest.TestCase):
    def test_voxel_cloud_is_bounded_and_keeps_rgb(self):
        cloud = VoxelCloud(.1, 2)
        cloud.add([[.01, 0, 0], [.02, 0, 0]], [[255, 0, 0], [0, 0, 255]])
        view = cloud.view()
        self.assertEqual(len(view["points"]), 1)
        self.assertEqual(view["colors_rgb"], [[128, 0, 128]])
        cloud.add([[1, 0, 0], [2, 0, 0]], [[1, 2, 3], [4, 5, 6]])
        self.assertEqual(len(cloud.view()["points"]), 2)
        self.assertEqual(cloud.dropped, 1)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cloud.ply"
            write_ply(path, cloud.view())
            text = path.read_text()
            self.assertIn("element vertex 2", text)
            self.assertIn("1 0 0 1 2 3", text)
            with self.assertRaises(FileExistsError): write_ply(path, cloud.view())

    def test_adaptive_cloud_keeps_separated_snapshots_within_point_budget(self):
        cloud = VoxelCloud(.1, 6, preserve_coverage=True)
        for position, color in ((-10., [255, 0, 0]), (0., [0, 255, 0]), (20., [0, 0, 255])):
            cloud.add([[position + offset, 0, 0] for offset in np.arange(8) * .1], [color] * 8)
            self.assertLessEqual(len(cloud.cells), 6)
        view = cloud.view()
        self.assertGreater(view["voxel_size_m"], .1)
        self.assertEqual(view["dropped_voxels"], 0)
        self.assertIn("coverage", view["retention"])
        for position, channel in ((-10., 0), (0., 1), (20., 2)):
            self.assertTrue(any(abs(point[0] - position) < 1 and color[channel] == 255
                                for point, color in zip(view["points"], view["colors_rgb"])))

        single_voxel = VoxelCloud(.1, 1, preserve_coverage=True)
        single_voxel.add([[-100., 0, 0], [-100., 0, 0], [100., 0, 0]], [[255, 0, 0]] * 2 + [[0, 0, 255]])
        view = single_voxel.view()
        np.testing.assert_allclose(view["points"], [[-100. / 3, 0, 0]])
        self.assertEqual(view["colors_rgb"], [[170, 0, 85]])

    def test_rays_preserve_occlusion_and_ignore_overhead(self):
        origin = [.5, .5, 1.]
        # A floor return behind a wall must not erase the wall or reveal its shadow.
        points = [[4.5, .5, 0], [2.5, .5, 1], [.5, 4.5, 0], [.5, 2.5, 4]]
        result = build_occupancy([(origin, points)], gravity_aligned=True, floor_z_m=0,
                                 resolution_m=1, padding_m=0, max_range_m=10)
        self.assertEqual(value_at(result, 1.5, .5), 0)
        self.assertEqual(value_at(result, 2.5, .5), 100)
        self.assertEqual(value_at(result, 3.5, .5), -1)
        self.assertEqual(value_at(result, 4.5, .5), -1)
        self.assertEqual(value_at(result, .5, 4.5), 0)
        # Ray budget cannot discard an observed obstacle while keeping a floor ray.
        bounded = build_occupancy([(origin, points[:2])], gravity_aligned=True, floor_z_m=0,
                                  resolution_m=1, padding_m=0, max_range_m=10, max_rays=1)
        self.assertEqual(value_at(bounded, 2.5, .5), 100)
        self.assertEqual(value_at(bounded, 3.5, .5), -1)

    def test_occupancy_rejects_unknown_scale_gravity_and_excess_bounds(self):
        scans = [([0, 0, 1], [[1, 0, 0]])]
        for options in ({"units": "arbitrary", "gravity_aligned": True, "floor_z_m": 0},
                        {"gravity_aligned": False, "floor_z_m": 0}, {"gravity_aligned": True}):
            with self.assertRaises(ValueError): build_occupancy(scans, **options)
        with self.assertRaisesRegex(ValueError, "max_cells"):
            build_occupancy(scans, gravity_aligned=True, floor_z_m=0, resolution_m=.001, max_cells=10)

    def test_nav2_export_values_orientation_and_metadata(self):
        source = grid([[0, 100], [-1, 0]], resolution=.05)
        source["origin"] = [-1.25, 2.5, 0.]
        with tempfile.TemporaryDirectory() as temporary:
            result = export_nav2(source, temporary)
            image = cv2.imread(result["pgm"], cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(image, [[205, 254], [254, 0]])
            metadata = yaml.safe_load(Path(result["yaml"]).read_text())
            self.assertEqual(metadata["origin"], [-1.25, 2.5, 0.])
            self.assertEqual(metadata["resolution"], .05)
            self.assertEqual(metadata["mode"], "trinary")
            with self.assertRaises(FileExistsError): export_nav2(source, temporary)
            with self.assertRaises(ValueError): export_nav2({**source, "gravity_aligned": False}, temporary)

    def test_astar_routes_around_inflated_obstacles_and_blocks_unknown(self):
        data = np.zeros((15, 15), int)
        data[3:12, 7] = 100
        route = astar_path(grid(data), [2.5, 7.5], [12.5, 7.5], inflation_radius_m=1.)
        self.assertTrue(route["success"])
        self.assertFalse(route["robot_commands"])
        for x, y in route["path"]:
            self.assertFalse(6 <= int(x) <= 8 and 2 <= int(y) <= 12)
        unknown = grid([[0, -1, 0]])
        self.assertFalse(astar_path(unknown, [.5, .5], [2.5, .5], inflation_radius_m=0)["success"])
        self.assertTrue(astar_path(unknown, [.5, .5], [2.5, .5], inflation_radius_m=0, allow_unknown=True)["success"])
        near_corner = np.zeros((7, 7), int); near_corner[2, 2] = 100
        self.assertEqual(astar_path(grid(near_corner), [3.5, 3.5], [5.5, 5.5], inflation_radius_m=1.)["status"],
                         "blocked_endpoint")

    def test_astar_never_cuts_blocked_diagonal_corners(self):
        result = astar_path(grid([[0, 100], [100, 0]]), [.5, .5], [1.5, 1.5], inflation_radius_m=0)
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "no_path")
        with self.assertRaises(ValueError): astar_path({**grid([[0]]), "units": "pixels"}, [.5, .5], [.5, .5])


if __name__ == "__main__": unittest.main()
