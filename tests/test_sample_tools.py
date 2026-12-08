import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile
import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"python"))
import fetch_examples as fetch
from studio_sample_tools import fetch_kitti_stereo,fetch_redwood_rgbd
from studio_extra_sources import StereoSource


def encoded(image,extension=".png"):
    success,data=cv2.imencode(extension,image)
    assert success
    return data.tobytes()


def packed(members):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as archive:
        for name,data in members.items():archive.writestr(name,data)
    return buffer.getvalue()


class MemoryRange(io.BytesIO):
    def __init__(self,url,budget,data):
        super().__init__(data);self.url=url;self.budget=budget;self.size=len(data);self.etag='"fixture"'
    def read(self,size=-1):
        start=self.tell();count=min(self.size-start,self.size if size<0 else size)
        self.budget.check(count);data=super().read(count)
        self.budget.record(self.url,start,count,len(data),{"status":206,"fixture":True})
        return data
    def at(self,offset,count):self.seek(offset);return self.read(count)

    def fetch_range(self, offset, count, *, budget):
        budget.check(count)
        data = bytes(self.getbuffer()[offset:offset + count])
        budget.record(self.url, offset, count, len(data), {"status": 206, "fixture": True})
        return data


class SampleToolTests(unittest.TestCase):
    def kitti(self,cache,max_skew_ns=2000,frame_count=2,grayscale=False):
        width,height=128,64;k=np.array([[90.,0,64.],[0,90.,32.],[0,0,1.]])
        camera_root="drive/";archive={};calibration={}
        donor=cache/"kitti_raw_0005_120"
        left_camera = 0 if grayscale else 2
        for number,translation in [(left_camera,[.02,.001,.001]),(left_camera+1,[-.18,.0012,.0011])]:
            prefix=camera_root+f"image_0{number}/"
            timestamps=[]
            for index in range(frame_count):
                # 0.1s cadence and an exact1000ns right-camera offset.
                seconds, ns = divmod(index * 100_000_000 + (1000 if number > left_camera else 0), 1_000_000_000)
                timestamps.append(f"2011-09-26 13:04:{32 + seconds:02d}.{ns:09d}")
                shape = (height, width) if grayscale else (height, width, 3)
                image=np.random.default_rng(index+number).integers(0,256,shape,np.uint8)
                name=f"{prefix}data/{index:010d}.png";archive[name]=encoded(image)
                if number==2 and not grayscale:
                    path=donor/"image_2"/f"{index:010d}.png";path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(archive[name])
            archive[prefix+"timestamps.txt"]=("\n".join(timestamps)+"\n").encode()
            calibration["P_rect_0"+str(number)]=np.c_[k,k@translation].ravel().tolist()
            calibration["S_rect_0"+str(number)]=[width,height]
            calibration["R_rect_0"+str(number)]=np.eye(3).ravel().tolist()
            calibration["K_0"+str(number)]=k.ravel().tolist();calibration["D_0"+str(number)]=[0.]*5
        content="".join(name+": "+" ".join(map(str,values))+"\n" for name,values in calibration.items()).encode()
        blobs={"https://fixture.invalid/kitti.zip":packed(archive),"https://fixture.invalid/calib.zip":packed({"calib/calib_cam_to_cam.txt":content})}
        item={"id":"stereo_fixture","name":"KITTI stereo fixture","format":"calibrated_stereo","homepage":"https://fixture.invalid/",
            "license":"fixture","license_url":"https://fixture.invalid/license","source":{
                "archive_url":"https://fixture.invalid/kitti.zip","archive_bytes":len(blobs["https://fixture.invalid/kitti.zip"]),
                "archive_etag":'"fixture"',"archive_camera_root":f"drive/image_{left_camera:02d}/",
                "archive_right_camera_root":f"drive/image_{left_camera+1:02d}/",
                "calibration_archive_url":"https://fixture.invalid/calib.zip","calibration_archive_root":"calib/",
                "frame_count":frame_count,"max_skew_ns":max_skew_ns}}
        if grayscale:
            item["source"].update(camera_pair=["00", "01"], reuse_from=[])
        return item,blobs

    def redwood(self,cache):
        image=np.full((48,64,3),100,np.uint8);depth=np.full((48,64),1234,np.uint16)
        camera={"width":64,"height":48,"intrinsic_matrix":[70.,0.,0.,0.,71.,0.,31.5,23.5,1.]}
        members={"camera_primesense.json":json.dumps(camera).encode(),"odometry.log":b"reference only\n",
                 "trajectory.log":b"reference only\n","rgbd.match":b"reference only\n"}
        for index in range(5):
            members[f"color/{index:05d}.jpg"]=encoded(image,".jpg");members[f"depth/{index:05d}.png"]=encoded(depth)
        data=packed(members);archive=cache.parent/"SampleRedwoodRGBDImages.zip";archive.write_bytes(data)
        item={"id":"redwood_fixture","name":"Redwood fixture","format":"rgbd_manifest","homepage":"https://fixture.invalid/",
              "license":"Sample terms separate","source":{"archive_url":"https://fixture.invalid/redwood.zip",
              "archive_bytes":len(data),"archive_sha256":hashlib.sha256(data).hexdigest()}}
        return item,archive

    def test_stereo_sampler_reuses_verified_left_frames_and_writes_clock_checked_calibration(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)/"cache";cache.mkdir();item,blobs=self.kitti(cache)
            budget=fetch.Budget(cache/"ledger.json",1_000_000)
            with mock.patch("fetch_examples.HTTPRange",side_effect=lambda url,budget:MemoryRange(url,budget,blobs[url])):
                result=fetch_kitti_stereo(item,cache,budget)
            root=Path(result["path"]);source=json.loads((root/"SOURCE.json").read_text());manifest=json.loads((root/"stereo.json").read_text())
            self.assertTrue(source["complete"]);self.assertEqual(source["sampling"]["reused_left_frames"],2)
            self.assertEqual(source["timestamps"]["observed_max_skew_ns"],1000)
            self.assertEqual(manifest["frames"][0]["right_timestamp_ns"]-manifest["frames"][0]["left_timestamp_ns"],1000)
            self.assertTrue(any(entry.get("crc32") for entry in source["files"]))
            stereo=StereoSource(root);self.assertEqual(stereo.count,2);self.assertTrue(stereo.stereo_supported)
            t2=np.linalg.solve(np.asarray(manifest["cameras"]["left"]["K"]),np.asarray(manifest["cameras"]["left"]["P"])[:,3])
            t3=np.linalg.solve(np.asarray(manifest["cameras"]["right"]["K"]),np.asarray(manifest["cameras"]["right"]["P"])[:,3])
            np.testing.assert_allclose(manifest["extrinsics"]["T_right_left_m"],t3-t2,atol=1e-12)
            with mock.patch("fetch_examples.HTTPRange",side_effect=AssertionError("cached sample attempted network")):
                again=fetch_kitti_stereo(item,cache,budget)
            self.assertTrue(again["cached"])

    def test_stereo_skew_failure_keeps_sample_incomplete(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)/"cache";cache.mkdir();item,blobs=self.kitti(cache,max_skew_ns=500)
            budget=fetch.Budget(cache/"ledger.json",1_000_000)
            with mock.patch("fetch_examples.HTTPRange",side_effect=lambda url,budget:MemoryRange(url,budget,blobs[url])):
                with self.assertRaisesRegex(fetch.DownloadError,"skew exceeds"):
                    fetch_kitti_stereo(item,cache,budget)
            self.assertFalse(json.loads((cache/item["id"]/"SOURCE.json").read_text())["complete"])

    def test_extended_stereo_sample_coalesces_adjacent_downloads(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            cache.mkdir()
            item, blobs = self.kitti(cache, frame_count=34)
            budget = fetch.Budget(cache / "ledger.json", 1_000_000)
            with mock.patch("fetch_examples.HTTPRange",
                            side_effect=lambda url, budget: MemoryRange(url, budget, blobs[url])):
                result = fetch_kitti_stereo(item, cache, budget)
            root = Path(result["path"])
            source = json.loads((root / "SOURCE.json").read_text())
            self.assertEqual(StereoSource(root).count, 34)
            self.assertEqual(source["sampling"]["reused_left_frames"], 34)
            self.assertEqual(source["sampling"]["reused_right_frames"], 0)
            self.assertTrue(all(file.get("crc32") for file in source["files"]
                                if file["path"].startswith(("image_2/", "image_3/"))))
            archive_url = item["source"]["archive_url"]
            image_ranges = [request for request in budget.data["requests"]
                            if request["url"] == archive_url and request["received"] > 20_000]
            self.assertEqual(len(image_ranges), 1)

    def test_grayscale_stereo_sample_records_bounded_parallel_transfers(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            cache.mkdir()
            item, blobs = self.kitti(cache, frame_count=130, grayscale=True)
            archive_url = item["source"]["archive_url"]
            budget = fetch.Budget(cache / "ledger.json", 3_000_000)
            with mock.patch("fetch_examples.HTTPRange",
                            side_effect=lambda url, budget: MemoryRange(url, budget, blobs[url])):
                result = fetch_kitti_stereo(item, cache, budget)
            root = Path(result["path"])
            source = json.loads((root / "SOURCE.json").read_text())
            manifest = json.loads((root / "stereo.json").read_text())
            self.assertEqual(source["sampling"]["camera_pair"], ["00", "01"])
            self.assertEqual(source["timestamps"]["observed_max_skew_ns"], 1000)
            self.assertEqual(manifest["frames"][-1]["right"], "image_1/0000000129.png")
            stereo = StereoSource(root)
            self.assertEqual(stereo.count, 130)
            image = stereo.read(129)
            np.testing.assert_array_equal(image[:, :, 0], image[:, :, 2])
            requests = budget.data["requests"]
            self.assertEqual(budget.bytes_done, sum(request["received"] for request in requests))
            large = [request for request in requests
                     if request["url"] == archive_url and request["received"] > 100_000]
            self.assertGreaterEqual(len(large), 2)

    def test_parallel_range_error_preserves_successful_images_and_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache = Path(temporary) / "cache"
            cache.mkdir()
            item, blobs = self.kitti(cache, frame_count=130, grayscale=True)
            archive_url = item["source"]["archive_url"]

            class InterruptedRange(MemoryRange):
                def fetch_range(self, offset, count, *, budget):
                    if self.url == archive_url and offset == 0:
                        budget.check(count)
                        budget.record(self.url, offset, count, 17, {"status": 206})
                        raise OSError("Fixture range interrupted")
                    return super().fetch_range(offset, count, budget=budget)

            ledger = cache / "ledger.json"
            budget = fetch.Budget(ledger, 3_000_000)
            with mock.patch("fetch_examples.HTTPRange",
                            side_effect=lambda url, budget: InterruptedRange(url, budget, blobs[url])):
                with self.assertRaisesRegex(OSError, "Fixture range interrupted"):
                    fetch_kitti_stereo(item, cache, budget)
            root = cache / item["id"]
            self.assertEqual(len(list((root / "image_1").glob("*.png"))), 130)
            self.assertFalse(json.loads((root / "SOURCE.json").read_text())["complete"])
            self.assertTrue(any(r["requested"] > 100_000 and r["received"] == 17
                                for r in budget.data["requests"]))
            budget = fetch.Budget(ledger, 3_000_000)
            with mock.patch("fetch_examples.HTTPRange",
                            side_effect=lambda url, budget: MemoryRange(url, budget, blobs[url])):
                fetch_kitti_stereo(item, cache, budget)
            source = json.loads((root / "SOURCE.json").read_text())
            self.assertTrue(source["complete"])
            self.assertEqual(source["sampling"]["reused_right_frames"], 130)

    def test_redwood_uses_column_major_intrinsics_explicit_depth_units_and_synthetic_clocks(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)/"cache";cache.mkdir();item,_=self.redwood(cache)
            budget=fetch.Budget(cache/"ledger.json",1_000_000)
            with mock.patch("fetch_examples.HTTPRange",side_effect=AssertionError("cached ZIP attempted network")):
                result=fetch_redwood_rgbd(item,cache,budget)
            root=Path(result["path"]);manifest=json.loads((root/"rgbd.json").read_text());source=json.loads((root/"SOURCE.json").read_text())
            np.testing.assert_array_equal(manifest["camera"]["K"],[[70.,0.,31.5],[0.,71.,23.5],[0.,0.,1.]])
            self.assertEqual(manifest["depth"]["units_per_meter"],1000)
            self.assertTrue(manifest["timing"]["synthetic"]);self.assertFalse(manifest["world"]["gravity_aligned"])
            self.assertEqual([frame["timestamp_ns"] for frame in manifest["frames"]],[0,100_000_000,200_000_000,300_000_000,400_000_000])
            self.assertTrue(all(frame["timestamp_ns"]==frame["depth_timestamp_ns"] for frame in manifest["frames"]))
            self.assertFalse(source["timestamps_available"]);self.assertEqual(budget.bytes_done,0)
            self.assertIn("Reference only",source["reference_files"]["odometry.log"])
            self.assertTrue((root/"source/odometry.log").is_file());self.assertTrue(source["complete"])

    def test_corrupt_redwood_archive_and_budget_limit_never_mark_complete(self):
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)/"cache";cache.mkdir();item,archive=self.redwood(cache)
            archive.write_bytes(archive.read_bytes()[:-1]+b"X")
            with self.assertRaisesRegex(fetch.DownloadError,"SHA256"):
                fetch_redwood_rgbd(item,cache,fetch.Budget(cache/"ledger.json",1_000_000))
            self.assertFalse(json.loads((cache/item["id"]/"SOURCE.json").read_text())["complete"])
        with tempfile.TemporaryDirectory() as temporary:
            cache=Path(temporary)/"cache";cache.mkdir();item,blobs=self.kitti(cache)
            budget=fetch.Budget(cache/"ledger.json",10)
            with mock.patch("fetch_examples.HTTPRange",side_effect=lambda url,budget:MemoryRange(url,budget,blobs[url])):
                with self.assertRaisesRegex(fetch.DownloadError,"Transfer budget"):
                    fetch_kitti_stereo(item,cache,budget)
            self.assertFalse(json.loads((cache/item["id"]/"SOURCE.json").read_text())["complete"])


if __name__=="__main__":unittest.main()
