import copy
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_scene_io import (SceneSnapshot,SceneValidationError,box_corners,load_scene,
    project_teacher_boxes_to_camera,render_primitives,rigid_transform,rotation_xyzw,
    save_review,save_scene,synthetic_scene,validate_review,validate_scene)


class SceneIoTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root=Path(self.temporary.name)
        self.ns=1305031102175304789
        self.k=[[100.,0.,100.],[0.,100.,80.],[0.,0.,1.]]
        self.camera_from_lidar=[[0.,-1.,0.,0.],[0.,0.,-1.,0.],[1.,0.,0.,0.],[0.,0.,0.,1.]]

    def teacher(self):
        return {"schema_version":1,"type":"SceneSnapshot","scene_id":"recording-17",
            "timestamp_ns":self.ns,"timestamp_domain":"shared_sensor_clock","frame_id":"lidar_flu","units":"meters",
            "source":"prediction","provenance":{"producer":"external_import","model_id":"teacher-test-model",
                "model_sha256":"a"*64,"notes":"Synthetic unit-test teacher output; no model was run"},
            "boxes":[{"id":"object-1","class_name":"car","center":[10.,0.,0.],"size":[4.,2.,2.],
                      "orientation_xyzw":[0.,0.,0.,1.],"confidence":.91}]}

    def project(self,scene=None,**options):
        args={"calibrated":True,"calibration_id":"known-calibration",
              "image_timestamp_ns":self.ns,"image_timestamp_domain":"shared_sensor_clock"}
        args.update(options)
        return project_teacher_boxes_to_camera(scene or self.teacher(),self.k,self.camera_from_lidar,[200,160],**args)

    def test_typed_scene_round_trip_preserves_ns_and_source(self):
        value=synthetic_scene(self.ns)
        typed=SceneSnapshot.from_dict(value)
        self.assertEqual(typed.timestamp_ns,self.ns)
        self.assertEqual(typed.provenance.annotation_origin,"synthetic")
        self.assertEqual(typed.boxes[0].source,"ground_truth")
        self.assertEqual(typed.occupancy.cells[-1].state,"unknown")
        self.assertIsNone(typed.occupancy.cells[-1].probability)
        path=save_scene(self.root/"scene.json",typed)
        self.assertEqual(load_scene(path),value)
        self.assertEqual(validate_scene(value),value)
        with self.assertRaises(FileExistsError):save_scene(path,value)
        save_scene(path,value,overwrite=True)
        self.assertFalse(list(self.root.glob("*.tmp")))

    def test_exact_time_and_metric_frame_contract(self):
        for key,value in [("timestamp_ns",float(self.ns)),("timestamp_ns",True),("timestamp_ns",1<<63),
                          ("units","arbitrary"),("units","pixels"),("frame_id","camera_optical")]:
            scene=self.teacher();scene[key]=value
            with self.subTest(field=key,value=value),self.assertRaises(SceneValidationError):validate_scene(scene)
        scene=self.teacher();scene["unexpected"]="silently ignored metadata"
        with self.assertRaises(SceneValidationError):validate_scene(scene)

    def test_invalid_geometry_confidence_and_source_are_rejected(self):
        mutations=[("size",[4,0,2]),("center",[math.nan,0,0]),("center",[10**400,0,0]),
                   ("center",[True,0,0]),("orientation_xyzw",[0,0,0,0]),("orientation_xyzw",[0,0,0,2]),
                   ("confidence",1.1),("confidence",False),("source","ground_truth")]
        for key,value in mutations:
            scene=self.teacher();scene["boxes"][0][key]=value
            with self.subTest(field=key,value=value),self.assertRaises(SceneValidationError):validate_scene(scene)
        scene=synthetic_scene(self.ns);scene["provenance"].pop("annotation_origin")
        with self.assertRaises(SceneValidationError):validate_scene(scene)
        scene=self.teacher();scene["boxes"].append(copy.deepcopy(scene["boxes"][0]))
        with self.assertRaisesRegex(SceneValidationError,"Duplicate box"):validate_scene(scene)

    def test_rigid_transforms_reject_scale_reflection_and_bool(self):
        matrices=[]
        matrix=np.eye(4);matrix[0,0]=2;matrices.append(matrix.tolist())
        matrix=np.eye(4);matrix[0,0]=-1;matrices.append(matrix.tolist())
        matrix=np.eye(4);matrix[3,0]=.1;matrices.append(matrix.tolist())
        matrix=np.eye(4);matrix[0,3]=np.inf;matrices.append(matrix.tolist())
        matrix=np.eye(4).tolist();matrix[3][3]=True;matrices.append(matrix)
        for matrix in matrices:
            with self.subTest(matrix=matrix),self.assertRaises(SceneValidationError):rigid_transform(matrix)
        scene=self.teacher();scene["frame_id"]="world"
        scene["T_world_frame"]=np.eye(4).tolist();scene["T_world_frame"][0][3]=1
        with self.assertRaises(SceneValidationError):validate_scene(scene)

    def test_bounded_collections_and_occupancy_consistency(self):
        scene=self.teacher();scene["boxes"].append({**scene["boxes"][0],"id":"second"})
        with patch("studio_scene_io.MAX_BOXES",1),self.assertRaises(SceneValidationError):validate_scene(scene)
        base=synthetic_scene(self.ns)
        for change in ("duplicate","index_outside","unknown_as_free","missing_class","invalid_probability"):
            scene=copy.deepcopy(base);cells=scene["occupancy"]["cells"]
            if change=="duplicate":cells.append(copy.deepcopy(cells[0]))
            if change=="index_outside":cells[0]["index"]=[30,0,0]
            if change=="unknown_as_free":cells[2]["state"]="free"
            if change=="missing_class":cells[0]["class_id"]=42
            if change=="invalid_probability":cells[0]["probability"]=-.1
            with self.subTest(change=change),self.assertRaises(SceneValidationError):validate_scene(scene)
        with patch("studio_scene_io.MAX_VERTICES",3),self.assertRaises(SceneValidationError):validate_scene(base)
        with patch("studio_scene_io.MAX_OCCUPANCY_CELLS",2),self.assertRaises(SceneValidationError):validate_scene(base)

    def test_json_loader_rejects_duplicates_nonfinite_and_large_files(self):
        path=self.root/"bad.json"
        path.write_text('{"timestamp_ns":1,"timestamp_ns":2}')
        with self.assertRaisesRegex(SceneValidationError,"Duplicate JSON"):load_scene(path)
        path.write_text('{"value":NaN}')
        with self.assertRaises(SceneValidationError):load_scene(path)
        path.write_bytes(b"x"*513)
        with patch("studio_scene_io.MAX_JSON_BYTES",512),self.assertRaises(SceneValidationError):load_scene(path)
        good=self.root/"existing.json";good.write_text("original bytes")
        bad=self.teacher();bad["units"]="pixels"
        with self.assertRaises(SceneValidationError):save_scene(good,bad,overwrite=True)
        self.assertEqual(good.read_text(),"original bytes")

    def test_render_primitives_preserve_full_rotation_and_frame(self):
        scene=synthetic_scene(self.ns)
        angle=math.pi/2
        scene["boxes"][0]["orientation_xyzw"]=[math.sin(angle/2),0,0,math.cos(angle/2)]
        transform=np.array([[0.,-1.,0.,2.],[1.,0.,0.,3.],[0.,0.,1.,4.],[0.,0.,0.,1.]])
        result=render_primitives(scene,T_target_source=transform,target_frame="world",include_free=True,include_unknown=True)
        self.assertEqual(result["frame_id"],"world")
        self.assertEqual(result["timestamp_ns"],self.ns)
        np.testing.assert_allclose(result["boxes"][0]["corners"],box_corners(scene["boxes"][0])@transform[:3,:3].T+transform[:3,3])
        np.testing.assert_allclose(rotation_xyzw(result["boxes"][0]["orientation_xyzw"]),transform[:3,:3]@rotation_xyzw(scene["boxes"][0]["orientation_xyzw"]),atol=1e-12)
        self.assertEqual(len(result["lines"]),4)
        self.assertEqual(len(result["points"]),3)
        np.testing.assert_allclose(result["points"][0]["position"],np.array([12.5,.5,.5])@transform[:3,:3].T+transform[:3,3])
        with self.assertRaises(SceneValidationError):render_primitives(scene,target_frame="world")

    def test_render_limits_are_explicit_and_never_mutate_input(self):
        scene=synthetic_scene(self.ns);original=copy.deepcopy(scene)
        default=render_primitives(scene)
        self.assertEqual(default["counts"]["hidden_by_state"],2)
        self.assertEqual(len(default["points"]),1)
        limited=render_primitives(scene,max_points=0,max_lines=1)
        self.assertTrue(limited["render_truncated"])
        self.assertEqual(limited["counts"]["occupancy_cells"],3)
        self.assertEqual(limited["counts"]["line_segments"],4)
        self.assertEqual(scene,original)

    def test_closed_vector_polygon_generates_closing_edge(self):
        scene=self.teacher();scene["boxes"]=[]
        scene["vector_map"]=[{"id":"crosswalk","class_name":"crosswalk","closed":True,
                              "points":[[0,0,0],[1,0,0],[1,1,0]],"confidence":.8}]
        result=render_primitives(scene)
        self.assertEqual(len(result["lines"]),3)
        self.assertEqual(result["lines"][-1]["end"],[0.,0.,0.])

    def test_teacher_projection_matches_known_camera_geometry(self):
        result=self.project()
        self.assertEqual(result["timestamp_ns"],self.ns)
        self.assertTrue(result["time_alignment_verified"])
        self.assertFalse(result["human_ground_truth"])
        self.assertEqual(result["source"],"pseudo_label_candidate")
        candidate=result["candidates"][0]
        np.testing.assert_allclose(candidate["bbox_xyxy"],[87.5,67.5,112.5,92.5],atol=1e-9)
        np.testing.assert_allclose(candidate["box_3d_camera"]["center"],[0,0,10])
        self.assertEqual(candidate["confidence"],.91)
        self.assertEqual(candidate["teacher_provenance"]["model_sha256"],"a"*64)
        self.assertEqual(candidate["teacher_box"]["center"],[10.,0.,0.])
        self.assertFalse(candidate["near_plane_clipped"])
        self.assertEqual(len(candidate["projection_edges_xy"]),12)
        self.assertEqual(validate_review(result),result)

    def test_teacher_near_plane_and_image_clipping_are_finite(self):
        scene=self.teacher();scene["boxes"][0].update(center=[.15,0,0],size=[.3,.04,.04])
        result=self.project(scene)
        candidate=result["candidates"][0]
        self.assertTrue(candidate["near_plane_clipped"])
        self.assertTrue(np.isfinite(candidate["bbox_xyxy"]).all())
        self.assertTrue(all(0<=x<=200 and 0<=y<=160 for edge in candidate["projection_edges_xy"] for x,y in edge))
        self.assertEqual(validate_review(result),result)
        scene=self.teacher();scene["boxes"][0]["center"]=[10,-9,0]
        result=self.project(scene)
        self.assertLess(result["candidates"][0]["bbox_in_image_fraction"],1.)
        self.assertEqual(result["candidates"][0]["bbox_xyxy"][2],200.)
        rejected=self.project(scene,min_image_fraction=.9)
        self.assertEqual(rejected["candidates"],[])
        self.assertEqual(rejected["rejected"][0]["reason"],"insufficient_projected_bbox_in_image")

    def test_teacher_rejects_behind_camera_outside_image_and_low_score(self):
        for center,reason in [([-10,0,0],"behind_near_plane"),([10,50,0],"outside_camera_image")]:
            scene=self.teacher();scene["boxes"][0]["center"]=center
            result=self.project(scene)
            self.assertEqual(result["candidates"],[])
            self.assertEqual(result["rejected"][0]["reason"],reason)
            validate_review(result)
        result=self.project(min_confidence=.95)
        self.assertEqual(result["rejected"][0]["teacher_confidence"],.91)

    def test_teacher_requires_metric_prediction_and_verified_rectification(self):
        with self.assertRaises(SceneValidationError):self.project(calibrated=False)
        with self.assertRaises(SceneValidationError):self.project(calibration_id="")
        with self.assertRaises(SceneValidationError):self.project(distortion=[.01,0,0,0,0])
        with self.assertRaises(SceneValidationError):self.project(synthetic_scene(self.ns))
        scene=self.teacher();scene["provenance"].pop("model_id")
        with self.assertRaises(SceneValidationError):self.project(scene)
        scene=self.teacher();scene["boxes"][0].pop("confidence")
        with self.assertRaises(SceneValidationError):self.project(scene)
        scene=self.teacher();scene["units"]="arbitrary"
        with self.assertRaises(SceneValidationError):self.project(scene)

    def test_teacher_time_domains_and_generic_frame_are_explicit(self):
        result=self.project(image_timestamp_ns=None,image_timestamp_domain=None)
        self.assertFalse(result["time_alignment_verified"])
        with self.assertRaises(SceneValidationError):self.project(image_timestamp_ns=self.ns+1)
        with self.assertRaises(SceneValidationError):self.project(image_timestamp_domain="another_clock")
        accepted=self.project(image_timestamp_ns=self.ns+10,max_time_delta_ns=10)
        self.assertEqual(accepted["time_delta_ns"],10)
        scene=self.teacher();scene["frame_id"]="world"
        with self.assertRaises(SceneValidationError):self.project(scene)
        result=project_teacher_boxes_to_camera(scene,self.k,image_size=[200,160],T_camera_source=self.camera_from_lidar,
            calibrated=True,calibration_id="world-to-optical")
        self.assertEqual(len(result["candidates"]),1)

    def test_review_export_retains_provenance_and_rejects_relabeling_or_geometry_changes(self):
        original=self.project()
        path=save_review(self.root/"review.json",original)
        self.assertEqual(json.loads(path.read_text()),original)
        changes=[("source","ground_truth"),("human_ground_truth",True)]
        for key,value in changes:
            review=copy.deepcopy(original);review[key]=value
            with self.subTest(field=key),self.assertRaises(SceneValidationError):save_review(self.root/"bad.json",review)
        for change in ("score","bbox","camera_center","provenance","time"):
            review=copy.deepcopy(original)
            if change=="score":review["candidates"][0]["confidence"]=.2
            if change=="bbox":review["candidates"][0]["bbox_xyxy"][0]+=1
            if change=="camera_center":review["candidates"][0]["box_3d_camera"]["center"][2]+=1
            if change=="provenance":review["candidates"][0]["teacher_provenance"]["model_id"]="different-model"
            if change=="time":review["time_alignment_verified"]=False
            with self.subTest(change=change),self.assertRaises(SceneValidationError):validate_review(review)
        self.assertFalse((self.root/"bad.json").exists())


if __name__=="__main__":unittest.main()
