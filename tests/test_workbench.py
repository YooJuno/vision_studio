"""Integration checks across native-worker tools, state and durable map formats."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
from studio_worker import Engine
from studio_workbench import Workbench
from studio_core import FileSource
from test_rgbd import Fixture
from test_worker_models import Detector


class WorkbenchTests(unittest.TestCase):
    def test_incomplete_typed_input_cannot_fall_back_to_approximate_mono(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture=Fixture(directory)
            (fixture.root/"rgbd.json").unlink()
            for format_name in ("calibrated_stereo","rgbd_manifest"):
                (fixture.root/"SOURCE.json").write_text(json.dumps({"dataset_format":format_name}))
                with self.assertRaisesRegex(ValueError,"incomplete"):FileSource(directory)
                raw=FileSource(fixture.root/"rgb0.png")
                self.assertTrue(raw.independent_images)
                self.assertFalse(raw.vo_supported)
                raw.close()

    def test_mapping_to_disk_localization_and_invalid_grid_stays_unavailable(self):
        with tempfile.TemporaryDirectory() as directory:
            fixture=Fixture(directory)
            worker=Engine()
            response,pixels=worker.handle({"op":"workbench","action":"mapping_run","path":directory,"max_frames":2})
            state=response["workspace"]
            self.assertTrue(pixels)
            self.assertEqual(state["report"]["pose_count"],2)
            self.assertFalse(state["report"]["grid_status"]["available"])
            response,_=worker.handle({"op":"workbench","action":"mapping_export","output_dir":str(Path(directory)/"output")})
            exports=response["workspace"]["report"]["exports"]
            self.assertTrue(Path(exports["ply"]).is_file())
            response,_=worker.handle({"op":"workbench","action":"localize","index":2})
            localization=response["workspace"]["report"]["localization"]
            self.assertTrue(localization["pose_valid"])
            self.assertFalse(localization["query_used_in_current_map"])
            response,_=worker.handle({"op":"workbench","action":"localize","index":2,"map_path":str(Path(exports["ply"]).parent)})
            self.assertTrue(response["workspace"]["report"]["localization"]["pose_valid"])
            json.dumps(response,allow_nan=False)
            with self.assertRaisesRegex(ValueError,"valid metric occupancy"):
                worker.handle({"op":"workbench","action":"grid_export","output_dir":directory})

    def test_grid_route_survives_ros_export_import_and_context_switch(self):
        with tempfile.TemporaryDirectory() as directory:
            work=Workbench();work.handle({"action":"grid_demo"})
            response,pixels=work.handle({"action":"plan","start":[1,0],"goal":[8,-2]})
            self.assertTrue(response["workspace"]["report"]["path_preview"]["success"])
            self.assertTrue(pixels)
            original=list(work.grid["data"])
            response,_=work.handle({"action":"grid_export","output_dir":directory})
            exports=response["workspace"]["report"]["exports"]
            work.handle({"action":"grid_open","path":exports["yaml"]})
            self.assertEqual(original,work.grid["data"])
            meta=yaml.safe_load(Path(exports["yaml"]).read_text());meta["mode"]="raw"
            Path(exports["yaml"]).write_text(yaml.safe_dump(meta))
            with self.assertRaisesRegex(ValueError,"trinary"):work.handle({"action":"grid_open","path":exports["yaml"]})
            work.handle({"action":"scene_demo"})
            self.assertIsNone(work.grid)
            with self.assertRaises(ValueError):work.handle({"action":"plan","start":[1,0],"goal":[8,-2]})

    def test_sequential_flow_reuses_raw_frame_and_keeps_rgb_intact(self):
        engine=Engine();engine.handle({"op":"demo"})
        request={"op":"frame","view":"motion","model":"flow_dis","overlays":False}
        first,_=engine.handle({**request,"index":0})
        self.assertEqual(first["view"],"rgb")
        self.assertFalse(first["motion"]["available"])
        with patch.object(engine.source,"frame",wraps=engine.source.frame) as frames:
            result,pixels=engine.handle({**request,"index":1})
            self.assertEqual(frames.call_count,1)
            self.assertEqual(result["motion"]["reference_index"],0)
            cached,again=engine.handle({**request,"index":1})
            self.assertEqual(pixels,again)
            self.assertTrue(cached["motion"]["cache_hit"])
        original=engine.cached_frame[0].copy()
        engine.handle({"op":"frame","index":1,"view":"quality"})
        np.testing.assert_array_equal(engine.cached_frame[0],original)

    def test_pixel_tracking_processes_skipped_transfers_and_seeks_reset(self):
        engine=Engine();engine.handle({"op":"demo"})
        engine.extra_models["nanodet"]=Detector("nanodet")
        request={"op":"frame","view":"detection","model":"nanodet","tracker_2d":"kalman_iou","overlays":False}
        first,_=engine.handle({**request,"index":0})
        repeated,_=engine.handle({**request,"index":0})
        self.assertEqual(first["tracks_2d"],repeated["tracks_2d"])
        self.assertTrue(repeated["tracking_2d"]["cache_hit"])
        second,pixels=engine.handle({**request,"index":1,"image":False})
        self.assertIsNone(pixels)
        self.assertEqual(first["tracks_2d"][0]["track_id"],second["tracks_2d"][0]["track_id"])
        third,_=engine.handle({**request,"index":2})
        self.assertGreater(third["tracks_2d"][0]["age_s"],second["tracks_2d"][0]["age_s"])
        sought,_=engine.handle({**request,"index":8})
        self.assertEqual(sought["tracking_2d"]["reset_reason"],"preview_seek")
        self.assertEqual(sought["tracks_2d"][0]["age_s"],0)


if __name__=="__main__":unittest.main()
