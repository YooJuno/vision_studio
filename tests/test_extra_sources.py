import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_core import read_image
from studio_extra_sources import StereoMappingSource, StereoSource


def write_png(path, image):
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("Could not encode stereo test image")
    path.write_bytes(encoded.tobytes())


def fixture(root):
    width,height=160,96;k=np.array([[110.,0,80.],[0,111.,48.],[0,0,1.]])
    translation=np.array([-.2,.004,.002]);t2=np.array([.02,.001,.001]);t3=t2+translation
    stamps=[1403636579763555584,1403636579863555587]
    cameras={};frames=[]
    for label,offset in [("left",t2),("right",t3)]:
        (root/label).mkdir()
        cameras[label]={"width":width,"height":height,"model":"pinhole","calibrated":True,
            "K":k.tolist(),"D":[0.,0.,0.,0.,0.],"P":np.c_[k,k@offset].tolist(),"R_rect":np.eye(3).tolist(),
            "frame_id":label+"_rectified_optical"}
        for index in range(2):
            image=np.random.default_rng(index+12).integers(0,256,(height,width,3),np.uint8)
            write_png(root/label/f"{index}.png",image)
    for index,stamp in enumerate(stamps):
        frames.append({"left":f"left/{index}.png","right":f"right/{index}.png",
                       "left_timestamp_ns":stamp,"right_timestamp_ns":stamp+1000})
    data={"schema_version":1,"type":"stereo","input_rectified":True,"consecutive_frames":True,
        "cameras":cameras,"extrinsics":{"R_right_left":np.eye(3).tolist(),"T_right_left_m":translation.tolist(),"units":"meters"},
        "timing":{"clock_id":"fixture_recorded_ns","shared_clock":True,"max_skew_ns":2000,"synthetic":False,"source":"Fixture sensor timestamps"},
        "frames":frames}
    (root/"stereo.json").write_text(json.dumps(data))
    return data,stamps


class StereoSourceTests(unittest.TestCase):
    def test_exact_independent_clocks_full_calibration_and_monocular_scope_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);original,stamps=fixture(root);source=StereoSource(root)
            self.assertEqual(source.count,2);self.assertEqual(source.timestamp_ns(0),stamps[0])
            self.assertEqual(source.timestamp_ns(1),stamps[1]);self.assertAlmostEqual(source.time(1),.100000003,places=12)
            self.assertTrue(source.timestamps_recorded);self.assertTrue(source.stereo_supported)
            np.testing.assert_array_equal(source.original_translation,original["extrinsics"]["T_right_left_m"])
            calibration=source.frame_calibration()
            np.testing.assert_array_equal(calibration["original_projection"],original["cameras"]["left"]["P"])
            np.testing.assert_array_equal(calibration["original_K"],original["cameras"]["left"]["K"])
            self.assertTrue(calibration["stereo_rectification_applied"])
            self.assertAlmostEqual(source.baseline_m,float(np.linalg.norm(source.original_translation)),places=12)
            right,meta=source.secondary_frame(1)
            self.assertEqual(right.shape,(96,160,3));self.assertEqual(meta["timestamp_ns"],stamps[1]+1000)
            self.assertEqual(meta["skew_ns"],1000);self.assertEqual(meta["max_skew_ns"],2000)
            self.assertEqual(meta["fx"],source.k[0,0]);self.assertTrue(meta["rectified"])
            self.assertIsNone(source.T_vehicle_camera_flu)
            metadata=source.dataset_metadata()
            self.assertIn("arbitrary scale",metadata["vo_scope"])
            self.assertTrue(metadata["streams"]["right"]["available"])
            self.assertFalse(metadata["streams"]["imu"]["available"])
            self.assertFalse(metadata["streams"]["ground_truth"]["available"])
            json.dumps((metadata,meta,calibration),allow_nan=False)

    def test_full_yz_translation_rectifies_epipolar_lines_and_metric_depth_geometry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);fixture(root);source=StereoSource(root)
            points=np.array([[.2,.1,4.],[-.3,.2,7.],[1.,-.2,12.]])
            other=points@source.original_rotation.T+source.original_translation
            projected=[];raw=[]
            for index,values in enumerate([points,other]):
                homogeneous=values@source.raw_k[index].T
                pixels=homogeneous[:,:2]/homogeneous[:,2:]
                raw.append(pixels)
                projected.append(cv2.undistortPoints(pixels.reshape(-1,1,2),source.raw_k[index],source.distortion[index],
                    R=source.rectification_rotations[index],P=source.projections[index][:,:3]).reshape(-1,2))
            self.assertGreater(np.max(np.abs(raw[0][:,1]-raw[1][:,1])),.01)
            np.testing.assert_allclose(projected[0][:,1],projected[1][:,1],atol=1e-8)
            p=source.stereo_parameters
            disparity=projected[0][:,0]-projected[1][:,0]
            depth=p["fx"]*p["baseline_m"]/(disparity-(p["cx_left"]-p["cx_right"]))
            rectified=points@source.rectification_rotations[0].T
            np.testing.assert_allclose(depth,rectified[:,2],rtol=1e-9,atol=1e-9)

    def test_one_pair_cache_is_bounded_and_returned_images_cannot_corrupt_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);fixture(root);source=StereoSource(root)
            with mock.patch("studio_extra_sources.cv2.remap",wraps=cv2.remap) as remap:
                left,_=source.frame(0);saved=left.copy();left[:]=0
                right,meta=source.secondary_frame(0)
                self.assertTrue(meta["pair_cache_hit"]);right[:]=0
                np.testing.assert_array_equal(source.read(0),saved)
                self.assertEqual(remap.call_count,2)
                source.frame(1);self.assertEqual(remap.call_count,4)
                source.close();source.frame(1);self.assertEqual(remap.call_count,6)
            before=source.k.copy()
            with self.assertRaisesRegex(ValueError,"both cameras"):source.set_calibration("one-camera.json")
            np.testing.assert_array_equal(source.k,before)

    def test_mapping_depth_preserves_metric_geometry_and_pair_timestamps(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)/"스테레오"
            root.mkdir()
            data, stamps = fixture(root)
            data["extrinsics"]["T_right_left_m"] = [-.2, 0., 0.]
            data["provenance"] = {"name": "테스트"}
            (root/"stereo.json").write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
            shift = 8
            for index in range(2):
                left = read_image(root/"left"/f"{index}.png")
                right = np.zeros_like(left)
                right[:, :-shift] = left[:, shift:]
                write_png(root/"right"/f"{index}.png", right)
            source = StereoMappingSource(root)
            image, depth, left_stamp, right_stamp = source.read(1)
            self.assertEqual(image.shape, (96,160,3))
            self.assertEqual(depth.dtype, np.dtype("float32"))
            self.assertEqual((left_stamp,right_stamp), (stamps[1],stamps[1]+1000))
            usable = depth[20:-20,40:-30]
            self.assertGreater(np.count_nonzero(usable), .75*usable.size)
            self.assertAlmostEqual(float(np.median(usable[usable>0])),
                                   source.k[0,0]*.2/shift, delta=.04)
            self.assertTrue(np.isfinite(depth).all())
            self.assertTrue(source.info()["depth"]["derived"])
            self.assertEqual(source.info()["provenance"]["name"],"테스트")
            self.assertFalse(source.world["gravity_aligned"])
            self.assertTrue(source.stereo.dataset_metadata()["stereo_mapping_supported"])

    def test_nonconsecutive_stereo_is_not_a_mapping_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, _ = fixture(root)
            data["consecutive_frames"] = False
            (root/"stereo.json").write_text(json.dumps(data))
            self.assertFalse(StereoSource(root).dataset_metadata()["stereo_mapping_supported"])
            with self.assertRaisesRegex(ValueError,"ordered pairs"):
                StereoMappingSource(root)

    def test_mismatched_clocks_skew_and_missing_timestamps_are_rejected(self):
        mutations=[("shared clock_id",lambda data:data["timing"].update(shared_clock=False)),
            ("same declared clock",lambda data:data["timing"].update(right_clock_id="another-clock")),
            ("skew exceeds",lambda data:data["frames"][0].update(right_timestamp_ns=data["frames"][0]["left_timestamp_ns"]+3000)),
            ("right_timestamp_ns",lambda data:data["frames"][0].pop("right_timestamp_ns")),
            ("strictly increase",lambda data:data["frames"][1].update(left_timestamp_ns=data["frames"][0]["left_timestamp_ns"],right_timestamp_ns=data["frames"][0]["right_timestamp_ns"]))]
        for message,mutate in mutations:
            with self.subTest(message=message),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);data,_=fixture(root);mutate(data);(root/"stereo.json").write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError,message):StereoSource(root)

    def test_unknown_units_vertical_or_swapped_camera_order_and_paths_are_rejected(self):
        mutations=[("meters",lambda data:data["extrinsics"].update(units="arbitrary")),
            ("horizontal",lambda data:data["extrinsics"].update(T_right_left_m=[0.,-.2,0.])),
            ("camera order",lambda data:data["extrinsics"].update(T_right_left_m=[.2,0.,0.])),
            ("within",lambda data:data["frames"][0].update(right="../outside.png")),
            ("distortion",lambda data:data["cameras"]["right"].update(distortion_model="equidistant"))]
        for message,mutate in mutations:
            with self.subTest(message=message),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);data,_=fixture(root);mutate(data);(root/"stereo.json").write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError,message):StereoSource(root)
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);fixture(root)
            (root/"SOURCE.json").write_text(json.dumps({"complete":False}))
            with self.assertRaisesRegex(ValueError,"incomplete"):StereoSource(root)


if __name__=="__main__":unittest.main()
