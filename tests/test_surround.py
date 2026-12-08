import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_surround import GroundCamera,SurroundSource,MODES
from studio_core import FileSource,metadata
from studio_worker import Engine
from surround_fixture import make_fixture,save_fixture


class SurroundTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)

    def test_black_pixels_remain_observed_and_weights_are_normalized(self):
        make_fixture(self.root)
        source=SurroundSource(self.root);source._prepare(0)
        feather,_=source.stitch("avm_feather")
        hard,_=source.stitch("avm_hard")
        self.assertEqual(int(source.coverage[10,10]),4)
        np.testing.assert_array_equal(feather[10,10],[75,75,75])
        np.testing.assert_array_equal(hard[10,10],[0,0,0])
        self.assertEqual(int(source.coverage[24,32]),0)
        np.testing.assert_array_equal(feather[24,32],[0,0,0])
        self.assertEqual(int(source.coverage[-1,-1]),0)

    def test_rotation_and_pixel_axes_match_numpy_orientation(self):
        yy,xx=np.indices((12,16))
        image=np.stack((xx,yy,xx+yy),-1).astype(np.uint8)
        for rotation in (0,90,180,270):
            w,h=(12,16) if rotation in (90,270) else (16,12)
            entry={"id":"front","model":"pinhole","roi":[0,0,w,h],"rotation_deg":rotation,
                "calibration":{"camera_matrix":[[12,0,8],[0,12,6],[0,0,1]],"dist_coeffs":[],
                    "resolution":[16,12],"project_matrix":np.eye(3).tolist()}}
            camera=GroundCamera(self.root,entry,(128,128),[100,100,110,110])
            expected=np.rot90(image,-rotation//90)
            np.testing.assert_array_equal(camera.warp(image)[camera.valid.astype(bool)],expected[camera.valid.astype(bool)])

    def test_fisheye_map_round_trips_to_projected_ground_points(self):
        entry={"id":"front","model":"opencv_fisheye","roi":[0,0,72,52],"rotation_deg":0,
            "calibration":{"camera_matrix":[[62,0,48],[0,60,32],[0,0,1]],
                "dist_coeffs":[-.03,.002,-.001,0],"resolution":[96,64],
                "scale_xy":[.9,.8],"shift_xy":[-4,-3],
                "project_matrix":[[.8,.04,-2],[.02,.75,2],[.0002,-.0001,1]]}}
        camera=GroundCamera(self.root,entry,(128,128),[100,100,110,110])
        yy,xx=np.where(camera.valid)
        select=np.linspace(0,len(xx)-1,50,dtype=int)
        expected=np.stack((xx[select],yy[select]),-1).astype(float)
        raw=np.ascontiguousarray(np.stack((camera.map_x[yy[select],xx[select]],camera.map_y[yy[select],xx[select]]),-1)).reshape(-1,1,2).astype(float)
        rectified=cv2.fisheye.undistortPoints(raw,camera.k,camera.d,P=camera.new_k)
        restored=cv2.perspectiveTransform(rectified,camera.homography).reshape(-1,2)
        np.testing.assert_allclose(restored,expected,atol=1e-4)

    def test_exact_camera_clocks_and_skew_survive_import(self):
        data=make_fixture(self.root,frames=2)
        wrapped=FileSource(self.root);info=metadata(wrapped)
        self.assertEqual(info["dataset_format"],"surround_avm")
        self.assertEqual(info["camera_count"],4)
        self.assertTrue(info["timestamps_recorded"])
        self.assertFalse(info["vo_supported"])
        self.assertIsNone(info["K"])
        self.assertEqual(info["units"],"pixels")
        self.assertEqual(info["surround"]["vehicle_rect"],data["canvas"]["vehicle_rect"])
        camera_info=info["camera_calibration"]["cameras"]["front"]
        front=data["cameras"][0]
        self.assertEqual(camera_info["rotation_deg"],front.get("rotation_deg",0))
        self.assertEqual(camera_info["project_matrix"],front["calibration"]["project_matrix"])
        self.assertEqual(wrapped.timestamp_ns(1),data["frames"][1]["timestamps_ns"]["front"])
        self.assertAlmostEqual(wrapped.time(1),.050000003,places=12)
        _,detail=wrapped.surround_frame(1)
        self.assertEqual(detail["timestamps_ns"],data["frames"][1]["timestamps_ns"])
        self.assertEqual(detail["skew_ns"],300)
        self.assertTrue(detail["synchronization_verified"])

    def test_gain_compensation_reduces_an_overlap_exposure_difference(self):
        make_fixture(self.root,colors=[(100,100,100),(120,120,120),(120,120,120),(120,120,120)])
        source=SurroundSource(self.root);source._prepare(0)
        plain,_=source.stitch("avm_feather")
        adjusted,gains=source.stitch("avm_feather_gain")
        np.testing.assert_allclose(gains,[1,5/6,5/6,5/6],atol=1e-6)
        np.testing.assert_array_equal(adjusted[10,10],[100,100,100])
        self.assertGreater(int(plain[10,10,0]),int(adjusted[10,10,0]))

    def test_unicode_calibration_file_and_homogeneous_scale_are_supported(self):
        data=make_fixture(self.root)
        calibration=data["cameras"][0]["calibration"]
        calibration["project_matrix"]=(np.eye(3)*1e15).tolist()
        (self.root/"보정.json").write_text(json.dumps(calibration),encoding="utf-8")
        data["cameras"][0]["calibration"]="보정.json"
        save_fixture(self.root,data)
        source=SurroundSource(self.root);source._prepare(0)
        self.assertEqual(source.coverage[10,10],4)
        storage=cv2.FileStorage("",cv2.FILE_STORAGE_WRITE|cv2.FILE_STORAGE_MEMORY|cv2.FILE_STORAGE_FORMAT_YAML)
        for key,value in calibration.items():storage.write(key,np.asarray(value))
        (self.root/"보정.yaml").write_text(storage.releaseAndGetString(),encoding="utf-8")
        data["cameras"][0]["calibration"]="보정.yaml"
        save_fixture(self.root,data)
        source=SurroundSource(self.root);source._prepare(0)
        self.assertEqual(source.coverage[10,10],4)

    def test_unrecorded_example_is_not_advertised_as_synchronized_video(self):
        make_fixture(self.root)
        source=SurroundSource(self.root)
        self.assertTrue(source.independent_images)
        self.assertFalse(source.timestamps_recorded)
        self.assertEqual(source.fps,0)
        _,detail=source.surround_frame(0)
        self.assertFalse(detail["synchronization_verified"])
        self.assertIsNone(detail["timestamps_ns"])
        self.assertIsNone(detail["skew_ns"])
        self.assertFalse(detail["metric_scale_available"])

    def test_invalid_camera_clock_and_geometry_contracts_are_rejected(self):
        original=make_fixture(self.root,frames=2)
        cases=[]
        bad=copy.deepcopy(original);bad["frames"][1]["timestamps_ns"]["left"]+=2_000;cases.append(bad)
        bad=copy.deepcopy(original);del bad["frames"][0]["timestamps_ns"]["left"];cases.append(bad)
        bad=copy.deepcopy(original);del bad["frames"][1]["timestamps_ns"];cases.append(bad)
        bad=copy.deepcopy(original);bad["frames"][1]["timestamps_ns"]["front"]=1.;cases.append(bad)
        bad=copy.deepcopy(original);bad["frames"][1]["timestamps_ns"]=bad["frames"][0]["timestamps_ns"];cases.append(bad)
        bad=copy.deepcopy(original);del bad["clock_domain"];cases.append(bad)
        bad=copy.deepcopy(original);bad["cameras"].pop();cases.append(bad)
        bad=copy.deepcopy(original);bad["cameras"][1]["id"]="front";cases.append(bad)
        bad=copy.deepcopy(original);bad["cameras"][0]["calibration"]["project_matrix"]=np.zeros((3,3)).tolist();cases.append(bad)
        bad=copy.deepcopy(original);bad["canvas"]["units"]="meters";cases.append(bad)
        bad=copy.deepcopy(original);bad["cameras"][0]["roi"]=[1,0,64,48];cases.append(bad)
        bad=copy.deepcopy(original);bad["frames"][0]["images"]["front"]="../outside.png";cases.append(bad)
        for i,bad in enumerate(cases):
            with self.subTest(case=i):
                save_fixture(self.root,bad)
                with self.assertRaises(ValueError):SurroundSource(self.root)

    def test_changed_resolution_and_incomplete_manifests_do_not_fall_back(self):
        data=make_fixture(self.root)
        ok, encoded=cv2.imencode(".png",np.zeros((12,16,3),np.uint8))
        self.assertTrue(ok)
        (self.root/data["frames"][0]["images"]["front"]).write_bytes(encoded.tobytes())
        with self.assertRaisesRegex(ValueError,"resolution"):
            SurroundSource(self.root).frame(0)
        (self.root/"surround.json").unlink()
        (self.root/"SOURCE.json").write_text(json.dumps({"complete":False,"dataset_format":"surround_avm","files":[]}))
        with self.assertRaises(ValueError):FileSource(self.root)

    def test_explicit_camera_image_can_be_opened_separately_for_2d_perception(self):
        data=make_fixture(self.root)
        engine=Engine();engine.handle({"op":"open","path":str(self.root)})
        info,_=engine.handle({"op":"open","path":str(self.root/data["frames"][0]["images"]["front"])})
        self.assertEqual(info["source"]["count"],1)
        self.assertNotEqual(info["source"]["dataset_format"],"surround_avm")
        self.assertFalse(info["source"]["vo_supported"])
        frame,pixels=engine.handle({"op":"frame","index":0})
        self.assertEqual(frame["view"],"rgb")
        self.assertEqual((frame["width"],frame["height"]),(64,48))
        self.assertEqual(len(pixels),64*48*4)

    def test_worker_views_cache_seek_and_vo_boundaries(self):
        make_fixture(self.root,frames=2)
        engine=Engine();engine.handle({"op":"open","path":str(self.root)})
        request={"op":"frame","index":0,"view":"surround","model":"avm_feather","preview_width":640}
        first,pixels=engine.handle(request)
        cached,again=engine.handle(request)
        self.assertEqual(first["view"],"surround")
        self.assertEqual(first["boxes"],[])
        self.assertEqual(first["events"],[])
        self.assertEqual(len(pixels),first["width"]*first["height"]*4)
        self.assertEqual(pixels,again)
        self.assertTrue(cached["surround"]["render_cache_hit"])
        for mode in MODES:
            result,_=engine.handle({**request,"model":mode})
            self.assertEqual(result["surround"]["algorithm"],mode)
            self.assertTrue(result["surround"]["frame_cache_hit"])
        next_frame,_=engine.handle({**request,"index":1})
        self.assertFalse(next_frame["surround"]["frame_cache_hit"])
        self.assertLessEqual(next_frame["performance"]["cache_bytes"],cached["performance"]["cache_bytes"])
        result,none=engine.handle({**request,"image":False})
        self.assertIsNone(none);self.assertEqual(result["image_bytes"],0)
        for op in ({"op":"vo_start","algorithm":"orb_vo"},{"op":"vo_step","index":0},
                   {**request,"view":"detection","model":"yolox_s"},{**request,"model":"unknown"}):
            with self.assertRaises(ValueError):engine.handle(op)
        engine.handle({"op":"demo"})
        with self.assertRaisesRegex(ValueError,"four-camera"):
            engine.handle(request)


if __name__=="__main__":unittest.main()
