from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_core import DemoSource
from studio_worker import Engine


class CountingDemo(DemoSource):
    def __init__(self):
        super().__init__()
        self.frame_calls=0
        self.mask_calls=0

    def frame(self,index):
        self.frame_calls+=1
        return super().frame(index)

    def semantic_mask(self,index):
        self.mask_calls+=1
        return super().semantic_mask(index)


class CountingSegmenter:
    def __init__(self):
        self.calls=0

    def predict(self,image):
        self.calls+=1
        return np.zeros(image.shape[:2],np.uint8),{"kind":"prediction","source":"test_model","processing_ms":5.}


class WorkerCacheTests(unittest.TestCase):
    def engine(self):
        engine=Engine()
        engine.source=CountingDemo()
        return engine

    def test_overlay_toggle_reuses_unmodified_pixels_and_temporal_state(self):
        engine=self.engine()
        original,pixels=engine.handle({"op":"frame","index":0,"overlays":False})
        _,overlaid=engine.handle({"op":"frame","index":0,"overlays":True})
        repeated,again=engine.handle({"op":"frame","index":0,"overlays":False})
        self.assertNotEqual(pixels,overlaid)
        self.assertEqual(pixels,again)
        self.assertEqual(engine.source.frame_calls,1)
        self.assertTrue(repeated["performance"]["frame_cache_hit"])
        self.assertEqual(original["tracking"],repeated["tracking"])
        self.assertEqual(original["tracks"],repeated["tracks"])
        self.assertTrue(repeated["performance"]["temporal_cache_hit"])
        next_frame,_=engine.handle({"op":"frame","index":1,"image":False})
        self.assertEqual(next_frame["tracks"][0]["hits"],2)
        seek,_=engine.handle({"op":"frame","index":0,"image":False})
        self.assertGreater(seek["tracking"]["epoch"],repeated["tracking"]["epoch"])
        self.assertEqual(engine.source.frame_calls,3)

    def test_mask_cache_is_bounded_and_invalidated_on_frame_change(self):
        engine=self.engine()
        person,deeplab=CountingSegmenter(),CountingSegmenter()
        engine.segmenter,engine.deeplab_segmenter=person,deeplab
        request={"op":"frame","index":0,"view":"segmentation","segmentation_model":"pphumanseg"}
        first,pixels=engine.handle(request)
        cached,again=engine.handle(request)
        self.assertEqual(person.calls,1)
        self.assertFalse(first["segmentation"]["cache_hit"])
        self.assertTrue(cached["segmentation"]["cache_hit"])
        self.assertEqual(cached["segmentation"]["processing_ms"],0.)
        self.assertEqual(cached["segmentation"]["original_processing_ms"],5.)
        self.assertEqual(pixels,again)
        engine.handle({**request,"segmentation_model":"annotation"})
        engine.handle({**request,"segmentation_model":"deeplabv3_mobilenet"})
        self.assertEqual(len(engine.mask_cache),2)
        maximum=960*540*(3+2)
        self.assertLessEqual(engine.cache_bytes(),maximum)
        engine.handle({**request,"index":1})
        self.assertEqual(person.calls,2)
        self.assertEqual(len(engine.mask_cache),1)
        self.assertEqual(engine.source.frame_calls,2)

    def test_new_source_and_weight_install_invalidate_cache(self):
        engine=self.engine()
        request={"op":"frame","index":0,"view":"segmentation"}
        engine.handle(request)
        engine.handle({"op":"demo","scenario":"rear_approach"})
        result,_=engine.handle(request)
        self.assertFalse(result["performance"]["frame_cache_hit"])
        self.assertFalse(result["segmentation"]["cache_hit"])
        with patch("studio_worker.install_model",return_value={"installed":True}):
            engine.handle({"op":"install_segmentation","model":"pphumanseg"})
        self.assertEqual(len(engine.mask_cache),0)

    def test_calibration_invalidates_decoded_frame(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            cv2.imwrite(str(root/"000.png"),np.zeros((480,640,3),np.uint8))
            calibration=root/"new_calibration.json"
            calibration.write_text('{"K":[[500,0,320],[0,500,240],[0,0,1]],"width":640,"height":480}')
            engine=Engine()
            engine.handle({"op":"open","path":str(root)})
            engine.handle({"op":"frame","index":0})
            engine.handle({"op":"calibration","path":str(calibration)})
            result,_=engine.handle({"op":"frame","index":0})
            self.assertFalse(result["performance"]["frame_cache_hit"])

    def test_preview_budget_only_changes_payload_not_vo_input(self):
        engine=self.engine()
        shapes=[]

        class Recorder:
            def step(self,image,index,timestamp,**kwargs):
                shapes.append(image.shape)
                return {"status":"initialized"},[]

        engine.vo=Recorder()
        low,low_pixels=engine.handle({"op":"vo_step","index":0,"preview_width":640})
        high,high_pixels=engine.handle({"op":"vo_step","index":1,"preview_width":960})
        self.assertEqual(shapes,[(540,960,3),(540,960,3)])
        self.assertEqual((low["width"],high["width"]),(640,960))
        self.assertEqual(len(low_pixels),640*360*4)
        self.assertEqual(len(high_pixels),960*540*4)
        self.assertLess(len(low_pixels),len(high_pixels))
        self.assertTrue(all(value>=0 for value in low["performance"]["stages_ms"].values()))
        for width in (True,0,1921,640.5):
            with self.assertRaisesRegex(ValueError,"Preview width"):
                engine.handle({"op":"frame","index":0,"preview_width":width})

    def test_original_nanoseconds_survive_frame_and_vo_responses(self):
        engine=self.engine()
        origin=1_305_031_102_175_304_789
        engine.source.timestamp_ns=lambda index:origin+index*100_000_001
        first,_=engine.handle({"op":"frame","index":0,"image":False})
        self.assertEqual(first["timestamp_ns"],origin)
        engine.handle({"op":"vo_start","algorithm":"orb_vo"})
        row,_=engine.handle({"op":"vo_step","index":0,"image":False})
        self.assertEqual(row["pose"]["timestamp_ns"],origin)
        self.assertEqual(row["relative_time_s"],0.)


if __name__=="__main__":
    unittest.main()
