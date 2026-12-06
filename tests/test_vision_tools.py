import json
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_vision_tools import Tracker2D,dense_flow,image_quality,_optimal_assignment


def detection(x,y=20.,width=40.,class_name="car",ident="external-id",confidence=.9):
    return {"bbox_xyxy":[x,y,x+width,y+30.],"class_name":class_name,"class_id":2,
            "confidence":confidence,"image_size":[640,480],"source":"prediction","track_id":ident}


class Tracker2DTests(unittest.TestCase):
    def test_both_methods_preserve_generated_ids_through_reordering_and_static_images(self):
        for method in ["iou","kalman_iou"]:
            with self.subTest(method=method):
                tracker=Tracker2D(method)
                first,info=tracker.update([detection(30),detection(200)],1403636579763555584)
                second,info=tracker.update([detection(200,ident="changed"),detection(30,ident="changed")],1403636579863555584)
                self.assertEqual([track["track_id"] for track in first],[track["track_id"] for track in second])
                self.assertNotIn("external-id",[track["track_id"] for track in second])
                self.assertTrue(all(track["status"]=="confirmed" for track in second))
                for track in second:
                    np.testing.assert_array_equal(track["velocity_px_s"],[0.,0.])
                    self.assertEqual(track["detection_source"],"prediction")
                    self.assertNotIn("velocity_mps",track)
                self.assertFalse(info["uses_input_track_ids"])
                self.assertFalse(info["ego_motion_compensated"])
                json.dumps((second,info),allow_nan=False)

    def test_optimal_gated_matching_avoids_greedy_loss(self):
        self.assertEqual(sorted(_optimal_assignment([[.4,.5],[.41,np.inf]])),[(0,1),(1,0)])
        self.assertEqual(_optimal_assignment(np.full((3,2),np.inf)),[])
        self.assertEqual(_optimal_assignment(np.empty((0,3))),[])
        # Greedy would consume the only match of the second track. The global
        # assignment preserves two feasible identities instead of spawning one.
        tracker=Tracker2D("kalman_iou")
        first,_=tracker.update([detection(0,width=10),detection(5,width=10)],0)
        second,_=tracker.update([detection(1,width=10),detection(-4,width=10)],100_000_000)
        self.assertEqual(len(second),2)
        self.assertEqual([track["track_id"] for track in second],[track["track_id"] for track in first])
        self.assertEqual([track["observed_bbox_xyxy"][0] for track in second],[-4.,1.])

    def test_kalman_coasting_reassociation_and_bounded_expiration(self):
        tracker=Tracker2D("kalman_iou",max_missing_frames=2)
        first,_=tracker.update([detection(20)],0)
        second,_=tracker.update([detection(24)],100_000_000)
        self.assertGreater(second[0]["velocity_px_s"][0],25.)
        coast,_=tracker.update([],200_000_000)
        self.assertEqual(coast[0]["status"],"coasting")
        self.assertFalse(coast[0]["observed_this_frame"])
        self.assertGreater(coast[0]["bbox_xyxy"][0],second[0]["bbox_xyxy"][0])
        restored,_=tracker.update([detection(32)],300_000_000)
        self.assertEqual(restored[0]["track_id"],first[0]["track_id"])
        self.assertEqual(restored[0]["status"],"confirmed")
        for stamp in [400_000_000,500_000_000,600_000_000]:
            tracks,_=tracker.update([],stamp)
        self.assertEqual(tracks,[])

    def test_class_gating_and_timestamp_seek_resolution_resets(self):
        tracker=Tracker2D()
        first,_=tracker.update([detection(20)],0)
        different,_=tracker.update([detection(20,class_name="person")],100_000_000)
        self.assertEqual(len(different),2)
        self.assertEqual(next(track for track in different if track["class_name"]=="person")["hits"],1)
        epoch=tracker.epoch
        replay,info=tracker.update([detection(20)],100_000_000)
        self.assertGreater(info["epoch"],epoch)
        self.assertEqual(info["reset_reason"],"non_monotonic_timestamp")
        self.assertNotEqual(replay[0]["track_id"],first[0]["track_id"])
        resized=detection(20);resized["image_size"]=[320,240]
        _,info=tracker.update([resized],200_000_000)
        self.assertEqual(info["reset_reason"],"image_size_changed")
        tracker.reset("preview_seek")
        _,info=tracker.update([resized],300_000_000)
        self.assertEqual(info["reset_reason"],"preview_seek")
        _,info=tracker.update([resized],3_000_000_000)
        self.assertEqual(info["reset_reason"],"temporal_gap")

    def test_integer_epoch_differences_preserve_nanosecond_velocity_units(self):
        tracker=Tracker2D("iou")
        stamp=1403636579763555584
        tracker.update([detection(20)],stamp)
        tracks,_=tracker.update([detection(21)],stamp+1)
        self.assertAlmostEqual(tracks[0]["velocity_px_s"][0],1e9,delta=.001)

    def test_detections_and_returned_results_do_not_mutate_replay_cache_or_tracker_state(self):
        tracker=Tracker2D("iou")
        supplied=[detection(20)]
        before=json.dumps(supplied)
        tracks,info=tracker.update(supplied,0)
        tracks[0]["bbox_xyxy"][0]=10000;tracks[0]["observed_bbox_xyxy"][0]=10000
        info["image_size"][0]=1
        replay,_=tracker.update(supplied,100_000_000)
        self.assertEqual(json.dumps(supplied),before)
        self.assertEqual(replay[0]["bbox_xyxy"][0],20.)
        self.assertEqual(replay[0]["image_size"],[640,480])

    def test_invalid_detections_suppression_and_capacity_remain_bounded(self):
        tracker=Tracker2D(max_tracks=3,max_detections=4,max_missing_frames=1)
        malformed=detection(0);malformed["bbox_xyxy"]=[0,0,np.nan,4]
        low=detection(0,confidence=.1)
        tracks,info=tracker.update([malformed,low,detection(10)],0)
        self.assertEqual(len(tracks),1);self.assertEqual(info["rejected_detections"],1)
        self.assertEqual(info["low_confidence_detections"],1)
        for index in range(1,25):
            tracks,info=tracker.update([detection(1000*index+50*other) for other in range(8)],index*100_000_000)
            self.assertLessEqual(len(tracks),3)
            self.assertLessEqual(len(tracker.tracks),3)
            self.assertEqual(info["detection_limit_dropped"],4)
        tracks,info=tracker.update([],float("nan"))
        self.assertFalse(tracks);self.assertEqual(info["state"],"suppressed")
        self.assertEqual(info["reset_reason"],"invalid_timestamp")
        with self.assertRaises(ValueError):Tracker2D("bytetrack")
        with self.assertRaises(ValueError):Tracker2D(iou_threshold=0)
        with self.assertRaises(ValueError):tracker.update({},0)


class OpticalFlowAndQualityTests(unittest.TestCase):
    @staticmethod
    def image():
        raw=np.random.default_rng(1234).integers(0,256,(192,256),np.uint8)
        return cv2.cvtColor(cv2.GaussianBlur(raw,(5,5),.7),cv2.COLOR_GRAY2BGR)

    def test_real_flow_recovers_known_translation_without_mutating_inputs(self):
        before=self.image();current=cv2.warpAffine(before,np.array([[1.,0.,3.],[0.,1.,2.]]),(256,192),borderMode=cv2.BORDER_REFLECT101)
        saved_before=before.copy();saved_current=current.copy()
        for method in ["farneback","dis"]:
            with self.subTest(method=method):
                visual,info=dense_flow(before,current,method)
                self.assertEqual(visual.shape,before.shape)
                self.assertEqual(visual.dtype,np.uint8)
                self.assertAlmostEqual(info["median_dx_px"],3.,delta=.6)
                self.assertAlmostEqual(info["median_dy_px"],2.,delta=.6)
                self.assertEqual(info["flow_units"],"pixels/frame")
                self.assertFalse(info["ttc_available"])
                self.assertFalse(info["ego_motion_compensated"])
                json.dumps(info,allow_nan=False)
        np.testing.assert_array_equal(before,saved_before);np.testing.assert_array_equal(current,saved_current)

    def test_static_flow_first_frame_and_size_validation(self):
        image=self.image()
        for method in ["farneback","dis"]:
            _,info=dense_flow(image,image,method)
            self.assertLess(info["median_magnitude_px"],.05)
        fallback,info=dense_flow(None,image)
        np.testing.assert_array_equal(fallback,image);self.assertFalse(info["available"])
        with self.assertRaisesRegex(ValueError,"equal sizes"):dense_flow(image,image[:100])
        with self.assertRaises(ValueError):dense_flow(image,image,"unknown")
        with self.assertRaises(ValueError):dense_flow(image.astype(float),image)

    def test_quality_reports_heuristics_and_unchanged_evidence_not_faults(self):
        sharp=self.image();blurred=cv2.GaussianBlur(sharp,(31,31),6.)
        crisp=image_quality(sharp);blur=image_quality(blurred,blurred.copy())
        self.assertGreater(crisp["laplacian_variance"],blur["laplacian_variance"]*5)
        self.assertTrue(blur["unchanged_candidate"])
        self.assertEqual(blur["mean_absolute_gray_delta"],0.)
        self.assertIn("unchanged_image_candidate",blur["candidates"])
        self.assertIsNone(crisp["unchanged_candidate"])
        self.assertEqual(image_quality(np.zeros((32,32),np.uint8))["dark_fraction"],1.)
        self.assertEqual(image_quality(np.full((32,32),255,np.uint8))["bright_fraction"],1.)
        self.assertNotIn("fault_confirmed",blur)
        json.dumps(blur,allow_nan=False)
        with self.assertRaises(ValueError):image_quality(sharp,sharp[:10])
        with self.assertRaises(ValueError):image_quality(np.zeros((10,10,4),np.uint8))


if __name__=="__main__":unittest.main()
