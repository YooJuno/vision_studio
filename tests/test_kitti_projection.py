import json
from pathlib import Path
import sys
import tempfile
import unittest
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_core import C,FileSource,corners,metadata,project
from studio_worker import Engine


class KittiProjectionTests(unittest.TestCase):
    @staticmethod
    def write_sample(root,stem,k,column,width=64,height=48,include_p2=True):
        for name in ["image_2","label_2","calib"]:
            (root/name).mkdir(exist_ok=True)
        cv2.imwrite(str(root/"image_2"/(stem+".png")),np.zeros((height,width,3),np.uint8))
        wrong=np.c_[np.array([[999,0,32],[0,999,24],[0,0,1]]),np.zeros(3)]
        projection=np.c_[k,column]
        rows=["P0: "+" ".join(str(v) for v in wrong.ravel())]
        if include_p2:
            rows.append("P2: "+" ".join(str(v) for v in projection.ravel()))
        (root/"calib"/(stem+".txt")).write_text("\n".join(rows)+"\n")
        (root/"label_2"/(stem+".txt")).write_text(
            "Car 0 0 0 0 0 20 20 1.5 1.8 4.0 1.0 2.0 10.0 0.0\n")
        return projection

    def test_full_projection_equals_image_camera_projection(self):
        k=np.array([[100.,0,50],[0,120,30],[0,0,1.]])
        column=np.array([-20.,6.,.5])
        projection=np.c_[k,column]
        label_optical=np.array([[1.,1.25,10.],[-2.,.5,15.]])
        camera_optical=label_optical+np.linalg.solve(k,column)
        full,valid=project(label_optical@C.T,k,projection)
        intrinsic,valid_camera=project(camera_optical@C.T,k)
        np.testing.assert_allclose(full,intrinsic,atol=1e-12)
        self.assertTrue(valid.all() and valid_camera.all())
        dropped,_=project(label_optical@C.T,k)
        self.assertGreater(np.max(np.abs(full-dropped)),.1)

    def test_matching_image_stem_and_native_camera2_center(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            k=np.array([[100.,0,50],[0,120,30],[0,0,1.]])
            column=np.array([-20.,6.,.5])
            p2=self.write_sample(root,"000013",k,column)
            self.write_sample(root,"000014",k*[[2,1,1],[1,2,1],[1,1,1]],[-40,8,.1],80,60)
            source=FileSource(root)
            image,boxes=source.frame(0)
            expected=C@(np.array([1.,1.25,10.])+np.linalg.solve(k,column))
            np.testing.assert_allclose(boxes[0]["center"],expected,atol=1e-12)
            np.testing.assert_allclose(source.projection,p2)
            np.testing.assert_allclose(source.k,k)
            self.assertEqual(boxes[0]["frame_id"],"camera_flu")
            self.assertTrue(source.calibration_source.endswith("000013.txt:P2"))
            info=metadata(source)
            self.assertFalse(info["vo_supported"])
            self.assertTrue(info["independent_images"])
            self.assertEqual(info["camera_calibration"]["label_frame"],"camera0_rectified_optical")
            # Native box coordinates are image-camera2 FLU. The retained P2
            # overlay must project the same eight corners, with no double shift.
            actual,valid=source.project_box(boxes[0])
            expected_uv,expected_valid=project(corners(boxes[0]),source.k)
            np.testing.assert_allclose(actual,expected_uv,atol=1e-12)
            np.testing.assert_array_equal(valid,expected_valid)
            image,boxes=source.frame(1)
            self.assertEqual(image.shape[:2],(60,80))
            self.assertEqual(source.k[0,0],200)
            self.assertTrue(source.calibration_source.endswith("000014.txt:P2"))
            self.assertEqual(source.frame_calibration()["width"],80)

    def test_missing_p2_does_not_use_gray_camera_p0(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            self.write_sample(root,"000013",np.eye(3),np.zeros(3),include_p2=False)
            with self.assertRaisesRegex(ValueError,"do not substitute another camera"):
                FileSource(root)

    def test_object_samples_cannot_run_temporal_vo_or_tracking(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            k=np.array([[100.,0,32],[0,100,24],[0,0,1.]])
            self.write_sample(root,"000013",k,[-20,0,0])
            engine=Engine()
            result,_=engine.handle({"op":"open","path":str(root)})
            self.assertFalse(result["source"]["vo_supported"])
            with self.assertRaisesRegex(ValueError,"[Ii]ndependent.*samples"):
                engine.handle({"op":"vo_start","algorithm":"orb_vo"})
            frame,pixels=engine.handle({"op":"frame","index":0})
            self.assertEqual(frame["camera_calibration"]["projection_key"],"P2")
            self.assertEqual(frame["tracking"]["state"],"suppressed")
            self.assertNotIn("tracks",frame)
            self.assertEqual(len(frame["boxes"]),1)
            self.assertTrue(pixels)

    def test_shared_sequence_calibration_is_still_temporal(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/"image_2").mkdir()
            cv2.imwrite(str(root/"image_2"/"0.png"),np.zeros((48,64,3),np.uint8))
            (root/"calib.txt").write_text("P2: 100 0 32 -20 0 100 24 0 0 0 1 0\n")
            source=FileSource(root)
            self.assertTrue(source.vo_supported)
            self.assertFalse(source.independent_images)
            self.assertAlmostEqual(source.label_to_image_translation[0],-.2)


if __name__=="__main__":
    unittest.main()
