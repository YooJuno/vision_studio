import importlib.util
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
from studio_lane import LaneSegmentation, MODEL_ID, MODEL_SPEC, _binary_logits, combine_masks, preprocess, valid_artifacts


class LaneAdapterTests(unittest.TestCase):
    def test_import_does_not_load_torch_or_fetch_remote_code(self):
        code = "import sys;sys.path.insert(0,sys.argv[1]);import studio_lane;assert 'torch' not in sys.modules"
        result = subprocess.run([sys.executable, "-c", code, str(ROOT / "python")],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_preprocessing_matches_official_rgb_resize_contract(self):
        image = np.empty((18, 32, 3), np.uint8)
        image[:] = [10, 20, 30]
        original = image.copy()
        batch = preprocess(image)
        self.assertEqual(batch.shape, (1, 3, 360, 640))
        self.assertEqual(batch.dtype, np.float32)
        self.assertTrue(batch.flags.c_contiguous)
        np.testing.assert_allclose(batch[0, :, 0, 0], np.array([30, 20, 10], np.float32) / 255)
        np.testing.assert_array_equal(image, original)
        for invalid in (None, np.empty((0, 10, 3), np.uint8), np.zeros((3, 4), np.uint8),
                        np.zeros((3, 4, 3), float)):
            with self.assertRaises(ValueError):
                preprocess(invalid)

    def test_binary_heads_keep_lane_overlap_and_nearest_ids(self):
        drivable = np.array([[0, 1], [1, 1]], np.uint8)
        lane = np.array([[0, 0], [0, 1]], np.uint8)
        result = combine_masks(drivable, lane, (4, 4))
        expected = np.repeat(np.repeat([[0, 1], [1, 2]], 2, axis=0), 2, axis=1)
        np.testing.assert_array_equal(result, expected)
        self.assertEqual(result.dtype, np.uint8)
        with self.assertRaises(ValueError):
            combine_masks(drivable, np.full((2, 2), 255, np.uint8), (4, 4))

    def test_binary_logits_match_argmax_including_ties(self):
        logits = np.random.default_rng(7).normal(size=(2, 19, 23)).astype(np.float32)
        logits[:, :3] = 0
        logits[1, 5:8] = logits[0, 5:8]
        np.testing.assert_array_equal(_binary_logits(logits), logits.argmax(0).astype(np.uint8))
        logits[0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            _binary_logits(logits)

    def test_unverified_artifacts_fail_before_model_code_runs(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            for artifact in MODEL_SPEC["artifacts"]:
                (path / artifact["filename"]).write_bytes(b"untrusted")
            self.assertFalse(valid_artifacts(path))
            with self.assertRaisesRegex(ValueError, "checksum"):
                LaneSegmentation(path)
            # A same-size substitution must fail SHA verification too.
            unexpected = b"raise RuntimeError('untrusted code ran')\n"
            (path / "TwinLite.py").write_bytes(unexpected)
            artifact = {"filename": "TwinLite.py", "bytes": len(unexpected),
                        "sha256": hashlib.sha256(b"#" * len(unexpected)).hexdigest()}
            with mock.patch.dict(MODEL_SPEC, {"artifacts": [artifact]}):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    LaneSegmentation(path)

    @unittest.skipUnless(valid_artifacts() and importlib.util.find_spec("torch") is not None,
                         "optional, pinned TwinLiteNet weights/code or torch are not installed")
    def test_published_cpu_model_returns_original_size_predictions(self):
        image = np.zeros((96, 160, 3), np.uint8)
        image[48:] = 100
        mask, info = LaneSegmentation().predict(image)
        self.assertEqual(mask.shape, image.shape[:2])
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(mask)) <= {0, 1, 2})
        self.assertTrue(info["available"])
        self.assertEqual(info["kind"], "prediction")
        self.assertEqual(info["model"], MODEL_ID)
        self.assertEqual(info["provider"], "PyTorch / CPU")
        self.assertEqual([entry["name"] for entry in info["classes"]],
                         ["background", "drivable_area", "lane_line"])
        self.assertGreater(info["processing_ms"], 0)


if __name__ == "__main__":
    unittest.main()
