import json
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_stereo import stereo_depth


class StereoDepthTests(unittest.TestCase):
    @staticmethod
    def pair(disparity=8):
        rng=np.random.default_rng(7654)
        left=rng.integers(0,256,(128,320),np.uint8)
        left=cv2.GaussianBlur(left,(3,3),.4)
        right=rng.integers(0,256,left.shape,np.uint8)
        right[:,:-disparity]=left[:,disparity:]
        return cv2.cvtColor(left,cv2.COLOR_GRAY2BGR),cv2.cvtColor(right,cv2.COLOR_GRAY2BGR)

    def test_real_sgbm_recovers_known_pixel_disparity_with_explicit_invalid_border(self):
        left,right=self.pair();left_saved=left.copy();right_saved=right.copy()
        visual,info,disparity=stereo_depth(left,right,rectified=True)
        self.assertEqual(disparity.shape,left.shape[:2]);self.assertEqual(disparity.dtype,np.float32)
        self.assertEqual(visual.shape,left.shape);self.assertEqual(visual.dtype,np.uint8)
        self.assertAlmostEqual(float(np.nanmedian(disparity[16:-16,96:-24])),8.,delta=.2)
        self.assertTrue(np.isnan(disparity[:,:32]).all())
        self.assertTrue((visual[:,:32]==0).all())
        self.assertGreater(info["valid_fraction"],.4)
        self.assertEqual(info["output_kind"],"disparity");self.assertEqual(info["units"],"pixels")
        self.assertFalse(info["metric_depth"])
        self.assertFalse(np.isinf(disparity).any())
        np.testing.assert_array_equal(left,left_saved);np.testing.assert_array_equal(right,right_saved)
        json.dumps(info,allow_nan=False)

    def test_metric_z_and_nonzero_principal_point_offset_use_correct_geometry(self):
        left,right=self.pair()
        _,info,depth=stereo_depth(left,right,fx=120.,baseline_m=.2,rectified=True)
        self.assertAlmostEqual(float(np.nanmedian(depth[16:-16,96:-24])),3.,delta=.1)
        self.assertTrue(info["metric_depth"]);self.assertEqual(info["units"],"meters")
        _,offset_info,offset_depth=stereo_depth(left,right,fx=120.,baseline_m=.2,rectified=True,cx_left=101.,cx_right=99.)
        self.assertEqual(offset_info["disparity_offset_px"],2.)
        self.assertAlmostEqual(float(np.nanmedian(offset_depth[16:-16,96:-24])),4.,delta=.1)
        self.assertIn("left rectified",info["depth_convention"])
        json.dumps(offset_info,allow_nan=False)

    def test_textureless_pairs_produce_no_fabricated_valid_depth_or_disparity(self):
        blank=np.zeros((96,256),np.uint8)
        for calibration in [{},{"fx":120.,"baseline_m":.2}]:
            visual,info,array=stereo_depth(blank,blank,rectified=True,**calibration)
            self.assertTrue(np.isnan(array).all());self.assertFalse(info["available"])
            self.assertEqual(info["valid_pixels"],0);self.assertIsNone(info["median"])
            self.assertFalse(visual.any());json.dumps(info,allow_nan=False)

    def test_metric_depth_outside_explicit_range_is_invalid_not_clamped(self):
        left,right=self.pair()
        _,info,depth=stereo_depth(left,right,fx=120.,baseline_m=.2,rectified=True,max_depth_m=2.)
        self.assertTrue(np.isnan(depth[16:-16,96:-24]).all())
        self.assertFalse(np.isinf(depth).any())
        self.assertEqual(info["max_depth_m"],2.)

    def test_unrectified_mismatched_and_invalid_calibration_inputs_fail_clearly(self):
        left,right=self.pair()
        with self.assertRaisesRegex(ValueError,"rectified"):stereo_depth(left,right)
        with self.assertRaisesRegex(ValueError,"equal sizes"):stereo_depth(left,right[:80],rectified=True)
        bad_parameters=[{"fx":120.},{"baseline_m":.2},{"fx":0.,"baseline_m":.2},
            {"fx":120.,"baseline_m":-1.},{"fx":np.nan,"baseline_m":.2},{"fx":True,"baseline_m":.2},
            {"cx_left":100.},{"cx_left":100.,"cx_right":np.inf},{"num_disparities":18},
            {"block_size":4},{"num_disparities":True},{"max_depth_m":0.},{"texture_threshold":-1.}]
        for parameters in bad_parameters:
            with self.subTest(parameters=parameters),self.assertRaises(ValueError):
                stereo_depth(left,right,rectified=True,**parameters)
        with self.assertRaisesRegex(ValueError,"too small"):
            stereo_depth(left[:,:32],right[:,:32],rectified=True)


if __name__=="__main__":unittest.main()
