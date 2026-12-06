import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_core import FileSource,DemoSource,VisualOdometry,metadata,write_run
from studio_datasets import CameraCalibration,timestamp_ns
from studio_segmentation import colorize


class Fixtures:
    @staticmethod
    def image(width=96,height=64):
        return np.random.default_rng(123).integers(0,256,(height,width,3),dtype=np.uint8)

    @classmethod
    def euroc(cls,root,model="pinhole",distortion_model="radtan",second=True):
        mav=root/"mav0"
        stamps=[1403636579763555584,1403636579813555587]
        matrix=np.eye(4); matrix[0,3]=.05
        data={"sensor_type":"camera","camera_model":model,"intrinsics":[70.,71.,48.,32.],
              "distortion_model":distortion_model,"distortion_coefficients":[-.1,.01,.001,-.001],
              "resolution":[96,64],"rate_hz":20,
              "T_BS":{"rows":4,"cols":4,"data":matrix.ravel().tolist()}}
        for name in ["cam0","cam1"] if second else ["cam0"]:
            folder=mav/name; (folder/"data").mkdir(parents=True)
            (folder/"sensor.yaml").write_text(json.dumps(data))
            rows=["#timestamp [ns],filename"]
            for stamp in stamps:
                cv2.imwrite(str(folder/"data"/(str(stamp)+".png")),cls.image())
                rows.append(f"{stamp},{stamp}.png")
            (folder/"data.csv").write_text("\n".join(rows)+"\n")
        for name,values in [("imu0","0.1,0.2,0.3,0,0,9.81"),
                            ("state_groundtruth_estimate0","1,2,3,1,0,0,0")]:
            folder=mav/name; folder.mkdir(parents=True)
            (folder/"data.csv").write_text("\n".join(f"{stamp},{values}" for stamp in stamps)+"\n")
            (folder/"sensor.yaml").write_text(json.dumps({"T_BS":data["T_BS"]}))
        return mav,stamps,data

    @classmethod
    def tum(cls,root,calibrated=True,distorted=True,depth=True):
        (root/"rgb").mkdir()
        times=["1305031102.175304001","1305031102.208637334"]
        for index,stamp in enumerate(times):
            cv2.imwrite(str(root/"rgb"/(stamp+".png")),cls.image())
        (root/"rgb.txt").write_text("# timestamp filename\n"+"\n".join(f"{stamp} rgb/{stamp}.png" for stamp in times)+"\n")
        config={"K":[[70,0,48],[0,71,32],[0,0,1]],"width":96,"height":64,"model":"pinhole",
                "D":[-.1,.01,.001,-.001,0] if distorted else [0,0,0,0,0],
                "depth_scale":5000,"calibration_source":"explicit test fixture"}
        if calibrated: (root/"calibration.json").write_text(json.dumps(config))
        if depth:
            (root/"depth").mkdir()
            depth_times=["1305031102.176304001","1305031102.209637334"]
            for stamp in depth_times:
                cv2.imwrite(str(root/"depth"/(stamp+".png")),np.full((64,96),5000,np.uint16))
            (root/"depth.txt").write_text("\n".join(f"{stamp} depth/{stamp}.png" for stamp in depth_times)+"\n")
        (root/"groundtruth.txt").write_text("\n".join(f"{stamp} 1 2 3 0 0 0 1" for stamp in times)+"\n")
        return times,config


class DatasetSourceTests(unittest.TestCase):
    def test_euroc_exact_sensor_clock_calibration_and_streams(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); mav,stamps,data=Fixtures.euroc(root)
            source=FileSource(root)
            info=metadata(source)
            self.assertEqual(info["dataset_format"],"euroc_mav")
            self.assertEqual(info["camera_view"],"cam0")
            self.assertTrue(info["timestamps_recorded"])
            self.assertEqual(source.timestamp_ns(0),stamps[0])
            self.assertEqual(source.timestamp_ns(1),stamps[1])
            self.assertAlmostEqual(source.time(1),.050000003,places=12)
            self.assertTrue(source.vo_supported)
            self.assertTrue(info["intrinsics_calibrated"])
            cal=source.frame_calibration()
            np.testing.assert_allclose(cal["original_K"],[[70,0,48],[0,71,32],[0,0,1]])
            np.testing.assert_allclose(source.k,cal["K"])
            self.assertEqual(cal["original_distortion"],data["distortion_coefficients"])
            self.assertEqual(cal["original_size"],[96,64])
            self.assertEqual(cal["processed_size"],[96,64])
            self.assertTrue(cal["undistortion_applied"])
            raw=cv2.imread(str(mav/"cam0"/"data"/(str(stamps[0])+".png")))
            expected=cv2.remap(raw,*source._adapter.calibration.maps,cv2.INTER_LINEAR)
            np.testing.assert_array_equal(source.frame(0)[0],expected)
            self.assertFalse(np.array_equal(expected,raw))
            for stream in ["cam0","cam1","imu","ground_truth"]:
                self.assertTrue(info["streams"][stream]["available"])
            self.assertEqual(info["streams"]["imu"]["count"],2)
            self.assertEqual(info["streams"]["ground_truth"]["quaternion_order"],"wxyz")
            self.assertFalse(info["streams"]["ground_truth"]["transform_applied"])
            self.assertIsNone(info["T_vehicle_camera_flu"])
            secondary,detail=source.secondary_frame(1)
            self.assertEqual(secondary.shape,(64,96,3))
            self.assertEqual(detail["timestamp_ns"],stamps[1])
            self.assertFalse(detail["stereo_rectification_applied"])
            selected=FileSource(mav/"cam1")
            self.assertEqual(selected.camera_view,"cam1")

    def test_equidistant_is_rectified_with_fisheye_model(self):
        data={"camera_model":"pinhole","intrinsics":[80,82,48,32],"resolution":[96,64],
              "distortion_model":"equidistant","distortion_coefficients":[-.01,.001,0,0]}
        cal=CameraCalibration("sensor.yaml",data,(96,64),True)
        points=np.array([[[.1,.2,1.]],[[.3,-.1,1.]]])
        raw,_=cv2.fisheye.projectPoints(points,np.zeros(3),np.zeros(3),cal.raw_k,cal.distortion)
        restored=cv2.fisheye.undistortPoints(raw,cal.raw_k,cal.distortion,P=cal.k).reshape(-1,2)
        homogeneous=points.reshape(-1,3)@cal.k.T
        np.testing.assert_allclose(restored,homogeneous[:,:2]/homogeneous[:,2:3],atol=1e-7)
        self.assertEqual(cal.info()["processed_camera_model"],"pinhole")

    def test_missing_secondary_and_unknown_model_do_not_fabricate_calibration(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); _,_,_=Fixtures.euroc(root,model="omni",second=False)
            source=FileSource(root)
            info=metadata(source)
            self.assertFalse(info["streams"]["cam1"]["available"])
            self.assertIsNone(info["K"])
            self.assertFalse(info["intrinsics_calibrated"])
            self.assertFalse(info["vo_supported"])
            self.assertEqual(source.frame(0)[0].shape,(64,96,3))

    def test_tum_timestamps_depth_registration_and_gt_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); times,_=Fixtures.tum(root)
            source=FileSource(root); info=metadata(source)
            self.assertEqual(source.timestamp_ns(0),1305031102175304001)
            self.assertEqual(source.timestamp_ns(1),1305031102208637334)
            self.assertAlmostEqual(source.time(1),.033333333,places=12)
            self.assertEqual(info["dataset_format"],"tum_rgbd")
            self.assertEqual(info["camera_view"],"rgb")
            self.assertTrue(info["streams"]["depth"]["available"])
            self.assertTrue(info["streams"]["ground_truth"]["available"])
            self.assertEqual(info["streams"]["ground_truth"]["pose_frame"],"rgb_optical_pose_in_mocap_world")
            self.assertEqual(info["streams"]["ground_truth"]["pose_convention"],"T_world_camera")
            self.assertEqual(info["streams"]["ground_truth"]["position_units"],"meters")
            self.assertFalse(info["streams"]["ground_truth"]["transform_applied"])
            depth,detail=source.read_depth(0)
            np.testing.assert_array_equal(depth,np.full((64,96),5000,np.uint16))
            self.assertEqual(detail["rgb_delta_ns"],1_000_000)
            self.assertEqual(detail["units_per_meter"],5000)
            self.assertEqual(detail["registered_to"],"raw_rgb")
            self.assertFalse(detail["processed_rgb_aligned"])
            self.assertIsNone(info["T_vehicle_camera_flu"])
            self.assertTrue(source.frame_calibration()["undistortion_applied"])

    def test_tum_missing_calibration_or_depth_payload_is_explicit(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); times,_=Fixtures.tum(root,calibrated=False,depth=False)
            (root/"depth.txt").write_text(f"{times[0]} depth/missing.png\n")
            source=FileSource(root); info=metadata(source)
            self.assertIsNone(info["K"])
            self.assertFalse(info["vo_supported"])
            self.assertFalse(info["intrinsics_calibrated"])
            self.assertFalse(info["streams"]["depth"]["available"])
            self.assertEqual(info["streams"]["depth"]["reference_count"],1)
            depth,detail=source.read_depth(0)
            self.assertIsNone(depth)
            self.assertIn("payload",detail["reason"])
            np.testing.assert_array_equal(source.frame(0)[0],Fixtures.image())

    def test_zero_distortion_and_explicit_nominal_flag(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); _,config=Fixtures.tum(root,distorted=False)
            config["intrinsics_calibrated"]=False
            config["calibration_kind"]="official_recommended_nominal"
            (root/"calibration.json").write_text(json.dumps(config))
            source=FileSource(root)
            self.assertTrue(source.vo_supported)
            self.assertFalse(metadata(source)["intrinsics_calibrated"])
            self.assertFalse(source.frame_calibration()["undistortion_applied"])
            self.assertTrue(source.read_depth(0)[1]["processed_rgb_aligned"])

    def test_sparse_curated_subset_is_not_a_consecutive_vo_stream(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); Fixtures.tum(root)
            (root/"SOURCE.json").write_text(json.dumps({"consecutive_frames":False}))
            source=FileSource(root)
            self.assertFalse(source.vo_supported)
            self.assertTrue(metadata(source)["timestamps_recorded"])
            self.assertIn("nonconsecutive",source.vo_unavailable_reason)

    def test_bad_clock_and_path_traversal_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); times,_=Fixtures.tum(root)
            (root/"rgb.txt").write_text(f"{times[1]} rgb/{times[1]}.png\n{times[0]} rgb/{times[0]}.png\n")
            with self.assertRaisesRegex(ValueError,"strictly increase"):
                FileSource(root)
            (root/"rgb.txt").write_text(f"{times[0]} ../outside.png\n")
            with self.assertRaisesRegex(ValueError,"relative"):
                FileSource(root)
        for invalid in ["nan","inf","0.0000000001"]:
            with self.assertRaises(ValueError):
                timestamp_ns(invalid)

    def test_camvid_independent_samples_keep_palette_and_unknown_intrinsics(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary); (root/"images").mkdir(); (root/"masks").mkdir()
            cv2.imwrite(str(root/"images"/"frame.png"),np.zeros((4,6,3),np.uint8))
            mask=np.tile(np.array([0,1,30],np.uint8),(4,2))
            cv2.imwrite(str(root/"masks"/"frame.png"),mask)
            entries=[{"id":0,"name":"Animal","color_rgb":[64,128,64]},
                     {"id":1,"name":"Archway","color_rgb":[192,0,128]},
                     {"id":30,"name":"Void","color_rgb":[0,0,0]}]
            (root/"classes.json").write_text(json.dumps({"classes":entries}))
            (root/"SOURCE.json").write_text(json.dumps({"dataset_format":"camvid","independent_samples":True}))
            source=FileSource(root); info=metadata(source)
            self.assertIsNone(info["K"])
            self.assertFalse(info["vo_supported"])
            self.assertFalse(info["timestamps_recorded"])
            self.assertEqual(info["dataset_format"],"camvid")
            self.assertEqual(info["camera_calibration"]["image_camera"],"unknown")
            self.assertIsNone(info["camera_calibration"]["T_image_optical_label_rect"])
            labels,detail=source.semantic_mask(0)
            self.assertEqual(detail["classes"],entries)
            image=source.frame(0)[0]
            overlay,detail=colorize(image,labels,detail)
            self.assertEqual(detail["classes"],entries)
            expected_bgr=np.array([[64,128,64],[128,0,192],[0,0,0]],np.uint8)
            expected=cv2.addWeighted(image,.25,np.tile(expected_bgr,(4,2,1)),.75,0)
            np.testing.assert_array_equal(overlay,expected)


class ExactClockAndFeatureCacheTests(unittest.TestCase):
    def test_vo_and_tum_export_preserve_original_epoch_nanoseconds(self):
        source=DemoSource(); vo=VisualOdometry("orb_vo",source.k)
        image=np.zeros((48,64,3),np.uint8)
        exact=1403636579763555584
        row,_=vo.step(image,0,0.,timestamp_ns=exact)
        self.assertEqual(row["timestamp_ns"],exact)
        with tempfile.TemporaryDirectory() as temporary:
            destination=Path(temporary)/"run"
            write_run(destination,vo,source)
            line=(destination/"trajectory.tum").read_text().splitlines()[1]
            self.assertEqual(line.split()[0],"1403636579.763555584")

    def test_orb_extracts_once_per_input_including_lost_frames(self):
        source=DemoSource(); vo=VisualOdometry("orb_vo",source.k)
        actual=vo.orb
        class Spy:
            calls=0
            def detectAndCompute(self,*args):
                self.calls+=1
                return actual.detectAndCompute(*args)
        spy=Spy();vo.orb=spy
        frames=[source.frame(0)[0],source.frame(1)[0],np.zeros((540,960,3),np.uint8),source.frame(3)[0]]
        for index,image in enumerate(frames):
            vo.step(image,index,index*.1)
            self.assertEqual(spy.calls,index+1)
            fresh=actual.detectAndCompute(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),None)
            if fresh[1] is None:
                self.assertIsNone(vo.previous_orb[1])
            else:
                np.testing.assert_array_equal(vo.previous_orb[1],fresh[1])
        before=spy.calls
        with self.assertRaises(ValueError):
            vo.step(frames[-1],6,.6)
        self.assertEqual(spy.calls,before)


if __name__=="__main__":
    unittest.main()
