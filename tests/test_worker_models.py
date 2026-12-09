from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_worker import Engine


class Detector:
    def __init__(self,name):self.name,self.calls=name,0
    def predict(self,image):
        self.calls+=1
        return [{"class_id":2,"class_name":"car","confidence":.8,"bbox_xyxy":[20.,30.,180.,140.],
                 "image_size":[image.shape[1],image.shape[0]],"source":"prediction"}],\
            {"model":self.name,"source":"test_detector","kind":"prediction","available":True,"processing_ms":10.}


class WorkerModelTests(unittest.TestCase):
    def engine(self):
        engine=Engine();engine.handle({"op":"demo"});return engine

    def test_detector_outputs_are_pixel_predictions_and_cache_does_not_mutate_rgb(self):
        engine=self.engine();detector=Detector("nanodet");engine.extra_models["nanodet"]=detector
        _,rgb=engine.handle({"op":"frame","index":0,"overlays":False})
        request={"op":"frame","index":0,"view":"detection","model":"nanodet","overlays":False}
        first,pixels=engine.handle(request)
        cached,again=engine.handle(request)
        _,rgb_again=engine.handle({"op":"frame","index":0,"overlays":False})
        self.assertEqual(detector.calls,1)
        self.assertNotEqual(pixels,rgb)
        self.assertEqual(pixels,again)
        self.assertEqual(rgb,rgb_again)
        self.assertEqual(first["view"],"detection")
        self.assertEqual(first["detections_2d"][0]["source"],"prediction")
        self.assertNotIn("center",first["detections_2d"][0])
        self.assertNotIn("distance",first["detections_2d"][0])
        self.assertTrue(cached["detection"]["cache_hit"])
        self.assertEqual(cached["detection"]["processing_ms"],0.)
        engine.handle({**request,"index":1})
        self.assertEqual(detector.calls,2)

    def test_model_choice_is_validated_and_unavailable_prediction_is_explicit(self):
        engine=self.engine()
        with self.assertRaisesRegex(ValueError,"Unknown 2D detection"):
            engine.handle({"op":"frame","index":0,"view":"detection","model":"segformer_b0_cityscapes"})
        with patch("studio_worker.get_model",side_effect=ImportError("Optional runtime unavailable")):
            result,pixels=engine.handle({"op":"frame","index":0,"view":"detection","model":"nanodet"})
        self.assertEqual(result["view"],"rgb")
        self.assertFalse(result["detection"]["available"])
        self.assertIn("runtime unavailable",result["detection"]["error"])
        self.assertNotIn("detections_2d",result)
        self.assertTrue(pixels)

    def test_weight_install_clears_prediction_instances_and_caches(self):
        engine=self.engine();engine.extra_models["nanodet"]=Detector("nanodet")
        engine.handle({"op":"frame","index":0,"view":"detection","model":"nanodet"})
        self.assertTrue(engine.detection_cache)
        with patch("studio_worker.install_extra_model",return_value={"installed":True}):
            result,_=engine.handle({"op":"install_model","model":"nanodet"})
        self.assertTrue(result["segmentation"]["installed"])
        self.assertFalse(engine.detection_cache)
        self.assertFalse(engine.extra_models)

    def test_detection_remains_available_when_frames_cannot_be_tracked(self):
        for flags,reason in [
            ({"independent_images":True},"independent_images"),
            ({"consecutive_frames":False},"nonconsecutive_frames"),
            ({"count":1},"single_frame"),
        ]:
            with self.subTest(reason=reason):
                engine=self.engine()
                engine.extra_models["nanodet"]=Detector("nanodet")
                for name,value in flags.items():
                    setattr(engine.source,name,value)
                result,pixels=engine.handle({"op":"frame","index":0,"view":"detection",
                    "model":"nanodet","tracker_2d":"kalman_iou"})
                self.assertTrue(pixels)
                self.assertTrue(result["detection"]["available"])
                self.assertEqual(len(result["detections_2d"]),1)
                self.assertNotIn("tracks_2d",result)
                self.assertEqual(result["tracking_2d"]["reset_reason"],reason)


if __name__=="__main__":unittest.main()
