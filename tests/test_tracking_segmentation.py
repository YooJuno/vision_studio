import io
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_core import DemoSource,FileSource
from studio_segmentation import install_model,colorize,valid_weights,model_path,PersonSegmentation,DeepLabSegmentation
from studio_tracking import CvGreedyTracker
from studio_worker import Engine

def detection(x,ident="ignored",class_name="car"):
    return {"center":[x,0,-.8],"size":[4,2,1.6],"yaw_rad":0,"class_name":class_name,
            "track_id":ident,"source":"ground_truth","frame_id":"camera_flu"}

class TrackingTests(unittest.TestCase):
    def test_generated_ids_persist_and_ignore_ground_truth_ids(self):
        tracker=CvGreedyTracker()
        tracks,info=tracker.update([detection(10,"GT-123"),detection(20,"GT-999")],0)
        identifiers=[track["track_id"] for track in tracks]
        self.assertEqual(identifiers,["cv-1","cv-2"])
        tracks,info=tracker.update([detection(20.2,"changed"),detection(10.2,"changed")],100_000_000)
        self.assertEqual([track["track_id"] for track in tracks],identifiers)
        self.assertAlmostEqual(tracks[0]["relative_velocity_mps"][0],2)
        self.assertEqual(tracks[0]["status"],"confirmed")
        self.assertEqual(info["input_source"],"ground_truth_boxes")
        self.assertFalse(info["uses_input_track_ids"])
        self.assertEqual(tracks[0]["source"],"prediction")
        self.assertEqual(tracks[0]["detection_source"],"ground_truth")

    def test_occlusion_coasts_then_reassociates_or_expires(self):
        tracker=CvGreedyTracker()
        tracker.update([detection(10)],0)
        tracker.update([detection(10.2)],100_000_000)
        tracks,_=tracker.update([],200_000_000)
        self.assertTrue(tracks[0]["predicted"])
        self.assertEqual(tracks[0]["status"],"coasting")
        self.assertAlmostEqual(tracks[0]["center"][0],10.4)
        tracks,_=tracker.update([detection(10.6)],300_000_000)
        self.assertEqual(tracks[0]["track_id"],"cv-1")
        tracks,_=tracker.update([],1_100_000_000)
        self.assertFalse(tracks)

    def test_gate_class_and_time_resets(self):
        tracker=CvGreedyTracker()
        tracker.update([detection(10)],0)
        tracks,_=tracker.update([detection(30)],100_000_000)
        self.assertTrue(any(t["track_id"]=="cv-2" for t in tracks))
        epoch=tracker.epoch
        tracks,info=tracker.update([detection(10)],100_000_000)
        self.assertGreater(info["epoch"],epoch)
        self.assertEqual(len(tracks),1)
        self.assertEqual(info["reset_reason"],"non_monotonic_timestamp")
        tracks,info=tracker.update([detection(10)],200_000_000,units="arbitrary")
        self.assertFalse(tracks)
        self.assertEqual(info["state"],"suppressed")
        tracker.reset()
        tracker.update([detection(10)],0)
        tracks,_=tracker.update([detection(10,class_name="pedestrian")],100_000_000)
        self.assertEqual(len(tracks),2)

class SegmentationTests(unittest.TestCase):
    def test_synthetic_semantic_ground_truth_and_overlay(self):
        source=DemoSource()
        image,_=source.frame(0)
        mask,info=source.semantic_mask(0)
        self.assertEqual(mask.shape,image.shape[:2])
        self.assertEqual(set(np.unique(mask)),{0,1,2,3})
        self.assertEqual(info["kind"],"ground_truth")
        overlay,info=colorize(image,mask,info)
        self.assertEqual(overlay.shape,image.shape)
        self.assertTrue(info["available"])
        self.assertTrue(all("color_rgb" in entry for entry in info["classes"]))
        self.assertFalse(np.array_equal(image,overlay))

    def test_imported_id_mask_and_missing_mask(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            (root/"0.png").write_bytes(cv2.imencode(".png",np.zeros((48,64,3),np.uint8))[1].tobytes())
            source=FileSource(root)
            mask,info=source.semantic_mask(0)
            self.assertIsNone(mask)
            (root/"masks").mkdir()
            expected=np.zeros((48,64),np.uint8); expected[:,32:]=7
            (root/"masks"/"0.png").write_bytes(cv2.imencode(".png",expected)[1].tobytes())
            source=FileSource(root)
            actual,info=source.semantic_mask(0)
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(info["source"],"provided_mask_annotation")
            self.assertEqual([e["id"] for e in info["classes"]],[0,7])

    def test_invalid_model_download_does_not_install_or_leave_partial_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            target=Path(temporary)/"model.onnx"
            with mock.patch("studio_segmentation.urllib.request.urlopen",return_value=io.BytesIO(b"invalid")):
                with self.assertRaisesRegex(ValueError,"SHA256"):
                    install_model(target)
            self.assertFalse(target.exists())
            self.assertEqual(list(Path(temporary).iterdir()),[])
            self.assertFalse(valid_weights(target))

    def test_worker_segmentation_view_and_missing_optional_model(self):
        engine=Engine(); engine.handle({"op":"demo"})
        rgb,_=engine.handle({"op":"frame","index":0})
        result,pixels=engine.handle({"op":"frame","index":0,"view":"segmentation"})
        self.assertEqual(result["view"],"segmentation")
        self.assertEqual(result["segmentation"]["kind"],"ground_truth")
        self.assertEqual(result["segmentation"]["source"],"synthetic_ground_truth")
        self.assertEqual(result["tracking"]["method"],"CV-greedy")
        self.assertEqual(len(pixels),rgb["image_bytes"])
        with mock.patch("studio_worker.PersonSegmentation",side_effect=ValueError("weights not installed")):
            result,pixels=engine.handle({"op":"frame","index":1,"view":"segmentation","segmentation_model":"pphumanseg"})
        self.assertEqual(result["view"],"rgb")
        self.assertFalse(result["segmentation"]["available"])
        self.assertEqual(result["segmentation"]["model"],"pphumanseg")
        self.assertIn("weights not installed",result["segmentation"]["error"])

    def test_missing_ground_truth_is_reported_without_changing_rgb(self):
        engine=Engine(); engine.handle({"op":"demo"})
        request={"op":"frame","index":0,"overlays":False}
        _,rgb=engine.handle(request)
        missing={"kind":"ground_truth","error":"No imported semantic mask for this camera frame"}
        with mock.patch.object(engine.source,"semantic_mask",return_value=(None,missing)):
            result,pixels=engine.handle({**request,"view":"segmentation","model":"annotation"})
        self.assertEqual(pixels,rgb)
        self.assertEqual(result["view"],"rgb")
        self.assertEqual(result["segmentation"]["kind"],"ground_truth")
        self.assertFalse(result["segmentation"]["available"])
        self.assertEqual(result["segmentation"]["error"],missing["error"])

    def test_person_segmenter_passes_onnx_bytes_from_non_ascii_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"모델.onnx"
            weights=b"fake model bytes"
            path.write_bytes(weights)
            with mock.patch("studio_segmentation.valid_weights",return_value=True), \
                 mock.patch("studio_segmentation.cv2.dnn.readNetFromONNX") as reader:
                PersonSegmentation(path)
        buffer=reader.call_args.args[0]
        self.assertEqual(buffer.dtype,np.uint8)
        self.assertEqual(buffer.tobytes(),weights)

    @unittest.skipUnless(valid_weights(model_path("pphumanseg")),"optional weights are not installed")
    def test_published_person_segmenter_cpu_inference(self):
        image=np.zeros((64,96,3),np.uint8)
        mask,info=PersonSegmentation().predict(image)
        self.assertEqual(mask.shape,image.shape[:2])
        self.assertTrue(set(np.unique(mask))<={0,1})
        self.assertEqual(info["kind"],"prediction")
        self.assertEqual(info["provider"],"OpenCV DNN / CPU")

    @unittest.skipUnless(valid_weights(model_path("deeplabv3_mobilenet"),"deeplabv3_mobilenet")
                         and importlib.util.find_spec("torch") is not None
                         and importlib.util.find_spec("torchvision") is not None,
                         "optional weights or torch runtime are not installed")
    def test_published_voc21_segmenter_cpu_inference(self):
        image=np.zeros((64,96,3),np.uint8)
        mask,info=DeepLabSegmentation().predict(image)
        self.assertEqual(mask.shape,image.shape[:2])
        self.assertTrue(set(np.unique(mask))<=set(range(21)))
        self.assertEqual(len(info["classes"]),21)
        self.assertIn("no road",info["class_scope"])
        self.assertEqual(info["provider"],"torchvision / CPU")

if __name__=="__main__":
    unittest.main()
