import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from studio_rgbd import RgbdSource, RgbdMappingSession, backproject, estimate_pnp, localize_frame, run_rgbd_mapping


class Fixture:
    def __init__(self, directory):
        self.root = Path(directory)
        self.width, self.height = 256, 192
        self.k = np.array([[220., 0, 127.5], [0, 220., 95.5], [0, 0, 1.]])
        random = np.random.default_rng(42).integers(0, 256, (self.height, self.width), np.uint8)
        texture = cv2.GaussianBlur(random, (3, 3), .7)
        bgr = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
        frames = []
        for i in range(3):
            image = cv2.warpAffine(bgr, np.array([[1., 0, -7 * i], [0, 1., 0]]), (self.width, self.height))
            cv2.imwrite(str(self.root / f"rgb{i}.png"), image)
            cv2.imwrite(str(self.root / f"depth{i}.png"), np.full((self.height, self.width), 3000, np.uint16))
            stamp = 1723544300123456789 + i * 100000000
            frames.append({"rgb": f"rgb{i}.png", "depth": f"depth{i}.png", "timestamp_ns": stamp, "depth_timestamp_ns": stamp})
        self.manifest = {"schema_version": 1, "type": "rgbd",
            "camera": {"width": self.width, "height": self.height, "K": self.k.tolist(),
                       "model": "pinhole", "rectified": True, "calibrated": True},
            "depth": {"registered_to": "rgb", "measurement": "optical_z", "units_per_meter": 1000, "invalid_value": 0},
            "timing": {"clock_id": "synthetic_fixture", "source": "known synthetic plane motion", "synthetic": True,
                       "max_rgb_depth_skew_ns": 0},
            "world": {"frame_id": "camera0_flu", "gravity_aligned": False}, "frames": frames}
        self.save(self.manifest)

    def save(self, value):
        (self.root / "rgbd.json").write_text(json.dumps(value), encoding="utf-8")


class RgbdTests(unittest.TestCase):
    def test_exact_clock_and_metric_optical_backprojection(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Fixture(temporary)
            source = RgbdSource(temporary)
            image, depth, stamp, depth_stamp = source.read(0)
            self.assertEqual(stamp, 1723544300123456789)
            self.assertEqual(stamp, depth_stamp)
            self.assertEqual(depth.dtype, np.float32)
            self.assertEqual(float(depth[50, 50]), 3.)
            point = backproject([[127.5, 95.5], [149.5, 95.5]], [3., 3.], source.k)
            np.testing.assert_allclose(point, [[0, 0, 3], [.3, 0, 3]])
            self.assertIn("not sensor capture", source.info()["timestamp_note"])

    def test_contract_rejects_uncalibrated_unregistered_wrong_time_and_scale(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Fixture(temporary)
            mutations = [lambda m: m["camera"].update(calibrated=False),
                         lambda m: m["camera"].update(rectified=False),
                         lambda m: m["depth"].update(registered_to="raw_rgb"),
                         lambda m: m["depth"].update(units_per_meter=0),
                         lambda m: m.update(units="arbitrary"),
                         lambda m: m["world"].update(units="centimeters"),
                         lambda m: m["frames"][1].update(timestamp_ns=1.5),
                         lambda m: m["frames"][1].update(depth_timestamp_ns=0),
                         lambda m: m["world"].update(T_world_camera0_flu=(np.eye(4)*2).tolist())]
            for mutation in mutations:
                value = copy.deepcopy(fixture.manifest); mutation(value); fixture.save(value)
                with self.assertRaises(ValueError): RgbdSource(temporary)
            fixture.save(fixture.manifest)
            cv2.imwrite(str(fixture.root / "depth1.png"), np.ones((20, 20), np.uint16))
            with self.assertRaisesRegex(ValueError, "dimensions"): RgbdSource(temporary).read(1)

    def test_actual_pnp_rejects_outliers_and_recovers_metric_transform(self):
        rng = np.random.default_rng(8)
        objects = rng.uniform([-1, -.6, 2], [1, .6, 5], (150, 3))
        k = np.array([[320., 0, 160], [0, 320., 120], [0, 0, 1]])
        rv, tv = np.array([.03, -.04, .02]), np.array([-.12, .02, .04])
        pixels = cv2.projectPoints(objects, rv, tv, k, None)[0][:, 0]
        pixels += rng.normal(0, .12, pixels.shape)
        pixels[:35] = rng.uniform([0, 0], [320, 240], (35, 2))
        cv2.setRNGSeed(0)
        result = estimate_pnp(objects, pixels, k)
        self.assertTrue(result["success"])
        self.assertGreater(result["inliers"], 100)
        transform = np.asarray(result["transform"])
        np.testing.assert_allclose(transform[:3, 3], tv, atol=.015)
        np.testing.assert_allclose(transform[:3, :3], cv2.Rodrigues(rv)[0], atol=.01)
        self.assertLess(result["reprojection_rmse_px"], .5)

    def test_orb_rgbd_mapping_known_plane_motion_and_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Fixture(temporary)
            cv2.setRNGSeed(0)
            session = RgbdMappingSession(temporary, {"max_points": 800, "max_landmarks": 500})
            for i in range(3): session.step(i)
            result = session.view(include_grid=True)
            self.assertEqual(result["accepted_poses"], 3)
            self.assertFalse(result["loop_closure"])
            self.assertFalse(result["gravity_aligned"])
            self.assertFalse(result["grid"]["available"])
            self.assertLessEqual(len(result["cloud"]["points"]), 800)
            self.assertLessEqual(len(result["landmarks"]["points"]), 500)
            np.testing.assert_allclose(result["poses"][2]["position"], [0, -14 * 3 / 220, 0], atol=.025)
            exports = session.export(Path(temporary) / "export")
            self.assertTrue(Path(exports["ply"]).is_file())
            rows = Path(exports["trajectory_tum"]).read_text().splitlines()
            self.assertTrue(rows[1].startswith("1723544300.123456789 "))
            self.assertTrue(json.loads(Path(exports["metadata"]).read_text())["complete"])
            with self.assertRaises(ValueError): session.export(Path(temporary) / "nav2", include_grid=True)
            with self.assertRaises(FileExistsError): session.export(Path(temporary) / "export")
            json.dumps(result, allow_nan=False)

    def test_failed_tracking_never_fuses_depth_at_a_held_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Fixture(temporary)
            session = RgbdMappingSession(temporary)
            session.step()
            before = session.cloud.view()
            cv2.imwrite(str(fixture.root / "rgb1.png"), np.full((fixture.height, fixture.width, 3), 100, np.uint8))
            row = session.step()
            self.assertFalse(row["pose_valid"])
            self.assertEqual(before, session.cloud.view())
            with self.assertRaises(ValueError): session.step(0)

    def test_saved_map_global_localization_recovers_held_out_rgb_pose(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Fixture(temporary)
            cv2.setRNGSeed(0)
            session = RgbdMappingSession(temporary)
            session.step(); session.step()
            image = session.source.read(2)[0]
            result = localize_frame(image, fixture.manifest["camera"], session.view())
            self.assertTrue(result["pose_valid"], str(result))
            self.assertGreater(result["inliers"], 20)
            np.testing.assert_allclose(result["position"], [0, -14 * 3 / 220, 0], atol=.03)
            self.assertFalse(result["loop_closure"])
            self.assertFalse(result["map_updated"])
            folder = Path(temporary) / "saved"; session.export(folder)
            recovered = localize_frame(image, fixture.manifest["camera"], folder)
            self.assertTrue(recovered["pose_valid"])
            no_match = localize_frame(np.zeros_like(image), fixture.manifest["camera"], folder)
            self.assertFalse(no_match["pose_valid"])
            self.assertNotIn("position", no_match)

    def test_explicit_gravity_and_floor_allow_offline_nav2_export(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = Fixture(temporary)
            fixture.manifest["world"].update(gravity_aligned=True, floor_z_m=-1.,
                                             alignment_source="known level synthetic camera, floor 1m below")
            fixture.save(fixture.manifest)
            session = RgbdMappingSession(temporary)
            session.step()
            grid = session.view(include_grid=True)["grid"]
            self.assertTrue(grid["available"])
            self.assertIn(100, grid["data"])
            exported = session.export(Path(temporary) / "navigation", include_grid=True)
            self.assertTrue(Path(exported["nav2"]["yaml"]).is_file())
            self.assertIn("not started", exported["nav2"]["note"])


if __name__ == "__main__": unittest.main()
