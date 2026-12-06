import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_core import C,DemoSource,FileSource,VisualOdometry,align_positions,corners,metadata,project,read_tum,write_run
from studio_worker import Engine


class GeometryTests(unittest.TestCase):
    def test_camera_axes_and_projection(self):
        np.testing.assert_allclose(C@np.array([0,0,10]),[10,0,0])
        k=np.array([[100.,0,50],[0,100,30],[0,0,1.]])
        uv,visible=project([[10,0,0],[10,-1,0],[10,0,1],[-1,0,0]],k)
        np.testing.assert_allclose(uv[:3],[[50,30],[60,30],[50,20]])
        self.assertEqual(visible.tolist(),[True,True,True,False])

    def test_oriented_box_preserves_size_and_center(self):
        box={"center":[10,2,-1],"size":[4,2,2],"yaw_rad":math.pi/2}
        points=corners(box)
        np.testing.assert_allclose(points.mean(0),box["center"])
        np.testing.assert_allclose(np.ptp(points,axis=0),[2,4,2])

    def test_sim3_and_se3_are_distinct(self):
        estimate=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
        rotation=np.array([[0,-1,0],[1,0,0],[0,0,1]],float)
        reference=3*estimate@rotation.T+[10,-2,7]
        aligned,report=align_positions(estimate,reference,scale=True)
        np.testing.assert_allclose(aligned,reference,atol=1e-10)
        self.assertAlmostEqual(report["scale"],3)
        _,rigid=align_positions(estimate,reference,scale=False)
        self.assertGreater(rigid["ate_rmse"],1)
        with self.assertRaises(ValueError):
            align_positions(np.zeros((4,3)),reference,scale=True)
        with self.assertRaises(ValueError):
            align_positions([[0,0,0],[1,0,0],[np.nan,0,0]],np.zeros((3,3)))


class SourceTests(unittest.TestCase):
    def test_unicode_image_and_mask_paths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "영상 자료"
            (root / "masks").mkdir(parents=True)
            frame = root / "카메라 01.png"
            image = np.full((48, 64, 3), (40, 90, 180), dtype=np.uint8)
            mask = np.full((48, 64), 7, dtype=np.uint8)
            frame.write_bytes(cv2.imencode(".png", image)[1].tobytes())
            (root / "masks" / frame.name).write_bytes(cv2.imencode(".png", mask)[1].tobytes())

            for selected in (root, frame):
                with self.subTest(selected=selected):
                    source = FileSource(selected)
                    np.testing.assert_array_equal(source.read(0), image)
                    actual_mask, _ = source.semantic_mask(0)
                    np.testing.assert_array_equal(actual_mask, mask)

    def test_kitti_color_camera_labels_and_times(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/"image_2").mkdir(); (root/"label_2").mkdir()
            for name in ["10","2"]:
                cv2.imwrite(str(root/"image_2"/(name+".png")),np.zeros((48,64,3),np.uint8))
            (root/"calib.txt").write_text(
                "P0: 500 0 32 0 0 500 24 0 0 0 1 0\n"
                "P2: 700 0 31 0 0 710 23 0 0 0 1 0\n")
            (root/"times.txt").write_text("0.1\n0.25\n")
            (root/"label_2"/"2.txt").write_text("Car 0 0 0 0 0 20 20 1.5 1.8 4.0 1.0 2.0 10.0 0.0\n")
            source=FileSource(root)
            self.assertEqual([p.stem for p in source.paths],["2","10"])
            self.assertEqual(source.k[0,0],700)
            self.assertEqual(source.time(1),.25)
            self.assertTrue(metadata(source)["intrinsics_calibrated"])
            _,boxes=source.frame(0)
            np.testing.assert_allclose(boxes[0]["center"],[10,-1,-1.25])
            np.testing.assert_allclose(boxes[0]["size"],[4,1.8,1.5])
            self.assertEqual(boxes[0]["source"],"ground_truth")
            self.assertAlmostEqual(boxes[0]["yaw_rad"],-math.pi/2)

    def test_calibration_rejects_distortion_and_size_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); cv2.imwrite(str(root/"0.png"),np.zeros((48,64,3),np.uint8))
            source=FileSource(root)
            self.assertFalse(metadata(source)["intrinsics_calibrated"])
            calibration={"K":[[50,0,32],[0,50,24],[0,0,1]],"width":64,"height":48,"D":[0,0,0,0]}
            path=root/"new.json"; path.write_text(json.dumps(calibration))
            source.set_calibration(path)
            self.assertTrue(metadata(source)["intrinsics_calibrated"])
            calibration["D"]=[.1]; path.write_text(json.dumps(calibration))
            with self.assertRaisesRegex(ValueError,"undistorted"):
                source.set_calibration(path)
            calibration["D"]=[]; calibration["width"]=80; path.write_text(json.dumps(calibration))
            with self.assertRaisesRegex(ValueError,"sizes differ"):
                source.set_calibration(path)

    def test_frame_size_change_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary)
            cv2.imwrite(str(root/"0.png"),np.zeros((48,64,3),np.uint8))
            cv2.imwrite(str(root/"1.png"),np.zeros((60,80,3),np.uint8))
            source=FileSource(root)
            with self.assertRaisesRegex(ValueError,"size changed"):
                source.frame(1)

    def test_video_sequential_decode_and_seek(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"source.avi"
            writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),12.,(64,48))
            if not writer.isOpened():
                self.skipTest("MJPG codec is not available")
            for value in [20,80,140]:
                writer.write(np.full((48,64,3),value,np.uint8))
            writer.release()
            source=FileSource(path)
            values=[source.frame(i)[0].mean() for i in [0,1,2,0]]
            source.close()
            np.testing.assert_allclose(values,[20,80,140,20],atol=6)
            self.assertAlmostEqual(source.fps,12)


class OdometryTests(unittest.TestCase):
    def test_strict_order_and_timestamp(self):
        source=DemoSource(); image=source.frame(0)[0]
        vo=VisualOdometry("orb_vo",source.k)
        vo.step(image,0,0)
        with self.assertRaisesRegex(ValueError,"every frame"):
            vo.step(image,2,.2)
        with self.assertRaisesRegex(ValueError,"timestamps"):
            vo.step(image,1,0)
        self.assertEqual(vo.index,0)

    def test_static_and_blank_images_do_not_invent_translation(self):
        rng=np.random.default_rng(8)
        textured=rng.integers(0,256,(96,128,3),dtype=np.uint8)
        k=[[100,0,64],[0,100,48],[0,0,1]]
        for method in ["orb_vo","klt_vo"]:
            for image in [textured,np.zeros_like(textured)]:
                vo=VisualOdometry(method,k)
                vo.step(image,0,0)
                row,_=vo.step(image.copy(),1,.1)
                np.testing.assert_allclose(row["position"],0,atol=1e-9)
                self.assertFalse(row["pose_valid"])
                self.assertNotEqual(row["status"],"tracked")

    def test_both_baselines_track_synthetic_forward_motion(self):
        source=DemoSource()
        frames=[source.frame(i)[0] for i in range(8)]
        for method in ["orb_vo","klt_vo"]:
            vo=VisualOdometry(method,source.k)
            for index,image in enumerate(frames):
                vo.step(image,index,source.time(index))
            accepted=[row for row in vo.rows if row["status"]=="tracked"]
            self.assertGreaterEqual(len(accepted),4)
            self.assertGreater(vo.rows[-1]["position"][0],3)
            self.assertEqual(vo.rows[-1]["units"],"arbitrary")
            for row in vo.rows:
                self.assertAlmostEqual(np.linalg.norm(row["orientation_xyzw"]),1.,places=6)

    def test_export_keeps_failures_in_manifest_not_accepted_tum(self):
        source=DemoSource(); vo=VisualOdometry("orb_vo",source.k)
        image=np.zeros((48,64,3),np.uint8)
        vo.step(image,0,0); vo.step(image,1,.1)
        with tempfile.TemporaryDirectory() as temporary:
            destination=Path(temporary)/"run"
            write_run(destination,vo,source)
            manifest=json.loads((destination/"run.json").read_text())
            self.assertEqual(len(manifest["frames"]),2)
            self.assertEqual(manifest["accepted_poses"],1)
            self.assertEqual(len(read_tum(destination/"trajectory.tum")),1)
            self.assertFalse(manifest["loop_closure"])
            self.assertEqual(manifest["units"],"arbitrary")
            with self.assertRaises(FileExistsError):
                write_run(destination,vo,source)

    def test_alignment_is_explicit_and_preserves_native_output(self):
        engine=Engine(); engine.handle({"op":"demo"})
        engine.handle({"op":"vo_start","algorithm":"orb_vo"})
        for index in range(8):
            engine.handle({"op":"vo_step","index":index,"image":False})
        original=copy.deepcopy(engine.vo.rows)
        result,_=engine.handle({"op":"vo_align"})
        self.assertEqual(result["units"],"meters")
        self.assertEqual(result["native_units"],"arbitrary")
        self.assertEqual(result["alignment"]["alignment"],"Sim3")
        self.assertGreater(result["alignment"]["evaluated_frames"],3)
        self.assertEqual(original,engine.vo.rows)


class TumTests(unittest.TestCase):
    def test_validation_and_quaternion_normalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/"trajectory.tum"
            path.write_text("# example\n0 1 2 3 0 0 0 2\n0.1 2 2 3 0 0 0 1\n")
            self.assertEqual(read_tum(path)[0][-1],1)
            for content in ["", "0 1 2 3 0 0 0 0\n", "0 0 0 0 0 0 0 1\n0 0 0 0 0 0 0 1\n",
                            "0 nan 0 0 0 0 0 1\n","wrong values\n"]:
                path.write_text(content)
                with self.assertRaises(ValueError):
                    read_tum(path)


if __name__=="__main__":
    unittest.main()
