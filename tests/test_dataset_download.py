import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from fetch_examples import (Budget, DownloadCancelled, DownloadError, HTTPRange, cache_lock, color_mask_to_ids,
    extract_zip, parse_legend, partial_tum_rgb, safe_path, timestamp_ns,
    verified_existing, write_file,fetch_dataset,kitti_timestamp_ns,reuse_zip_member)


class Response(io.BytesIO):
    def __init__(self, data, status, headers):
        super().__init__(data)
        self.status, self.headers, self.bytes_read = status, headers, 0

    def read(self, size=-1):
        data = super().read(size)
        self.bytes_read += len(data)
        return data


class RangeServer:
    def __init__(self, payload, mode="range"):
        self.payload, self.mode, self.responses = payload, mode, []

    def __call__(self, request):
        begin, end = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)",
            request.get_header("Range")).groups())
        payload = self.payload[begin:end+1]
        headers = {"Content-Range": f"bytes {begin}-{end}/{len(self.payload)}",
                   "Content-Length": str(end-begin+1), "ETag": '"same"'}
        status = 206
        if self.mode == "ignore":
            status, payload = 200, self.payload
            headers = {"Content-Length": str(len(payload))}
        elif self.mode == "wrong_range":
            headers["Content-Range"] = f"bytes {begin+1}-{end+1}/{len(self.payload)+1}"
        elif self.mode == "chunked":
            headers.pop("Content-Length")
        elif self.mode == "truncate" and len(payload) > 1:
            payload = payload[:-1]
        elif self.mode == "changed_etag" and self.responses:
            headers["ETag"] = '"different"'
        response = Response(payload, status, headers)
        self.responses.append(response)
        return response


class DatasetDownloadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.budget = Budget(self.root/"ledger.json", 10000)

    def remote(self, server):
        return HTTPRange("https://official.example/sample.zip", self.budget, opener=server)

    def test_range_ignored_never_reads_body(self):
        server = RangeServer(b"do not download this whole archive", "ignore")
        with self.assertRaisesRegex(DownloadError, "ignored HTTP Range"):
            self.remote(server)
        self.assertEqual(server.responses[0].bytes_read, 0)
        self.assertEqual(self.budget.data["body_bytes"], 0)

    def test_wrong_range_never_reads_body(self):
        server = RangeServer(b"0123456789", "wrong_range")
        with self.assertRaisesRegex(DownloadError, "Content-Range"):
            self.remote(server)
        self.assertEqual(server.responses[0].bytes_read, 0)

    def test_chunked_range_is_bounded_by_exact_content_range(self):
        remote = self.remote(RangeServer(b"0123456789", "chunked"))
        self.assertEqual(remote.at(2, 3), b"234")
        self.assertEqual(self.budget.data["body_bytes"], 4)

    def test_new_operation_has_fresh_cap_and_preserves_transfer_audit(self):
        server = RangeServer(b"0123456789")
        remote = self.remote(server)
        self.assertEqual(remote.at(0, 4), b"0123")
        resumed = Budget(self.root/"ledger.json", 5)
        self.assertEqual(resumed.remaining, 5)
        self.assertEqual(resumed.data["body_bytes"],5)
        remote.budget = resumed
        self.assertEqual(remote.at(4,5),b"45678")
        self.assertEqual(resumed.bytes_done,5)
        self.assertEqual(resumed.data["body_bytes"],10)
        calls = len(server.responses)
        with self.assertRaises(DownloadError):
            remote.at(4, 1)
        self.assertEqual(len(server.responses), calls)

    def test_windows_ledger_retries_temporary_sharing_denial(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "ledger.json"
            budget = Budget(ledger, 100)
            original_replace = Path.replace
            calls = []

            def replace_once_denied(path, target):
                calls.append(path)
                if len(calls) == 1:
                    raise PermissionError("Windows reader holds the ledger")
                return original_replace(path, target)

            with patch.object(sys, "platform", "win32"), patch.object(Path, "replace", replace_once_denied):
                budget.record("https://example.invalid/sample.zip", 0, 3, 3, {"status": 206})
            self.assertEqual(len(calls), 2)
            self.assertEqual(json.loads(ledger.read_text())["body_bytes"], 3)
            self.assertFalse(ledger.with_suffix(".tmp").exists())

    def test_progress_cancellation_counts_received_chunk_and_releases_lock(self):
        events=[]
        state={"cancel":False}
        def progress(event):
            events.append(event)
            if event["bytes_done"]>1000:
                state["cancel"]=True
        budget=Budget(self.root/"ledger.json",1000000,dataset_id="test",
            progress=progress,cancel=lambda:state["cancel"])
        server=RangeServer(b"a"*500000)
        remote=HTTPRange("https://official.example/large.zip",budget,opener=server)
        with self.assertRaises(DownloadCancelled):
            with cache_lock(self.root):
                remote.at(0,500000)
        self.assertFalse((self.root/"dataset-download.lock").exists())
        self.assertEqual(budget.bytes_done,1+262144)
        self.assertTrue(all(e["bytes_done"]+e["bytes_remaining"]==1000000 for e in events))
        self.assertEqual(events[-1]["dataset_id"],"test")
        self.assertEqual(events[-1]["budget_scope"],"operation")

    def test_truncated_range_counts_received_bytes(self):
        remote = self.remote(RangeServer(b"0123456789", "truncate"))
        with self.assertRaisesRegex(DownloadError, "Truncated"):
            remote.at(1, 5)
        self.assertEqual(self.budget.data["body_bytes"], 5)
        self.assertEqual(self.budget.data["requests"][-1]["received"], 4)

    def test_etag_change_rejects_body(self):
        server = RangeServer(b"0123456789", "changed_etag")
        remote = self.remote(server)
        with self.assertRaisesRegex(DownloadError, "ETag changed"):
            remote.at(2, 3)
        self.assertEqual(server.responses[-1].bytes_read, 0)

    def test_zip_extract_checks_member_crc(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("dataset/image.png", b"not a real PNG, known ZIP payload")
        remote = self.remote(RangeServer(buffer.getvalue()))
        with zipfile.ZipFile(remote) as archive:
            info = archive.getinfo("dataset/image.png")
            result = extract_zip(remote, info, self.root/"dataset", "image.png")
            self.assertEqual((self.root/"dataset/image.png").read_bytes(), b"not a real PNG, known ZIP payload")
            self.assertEqual(result["member"], "dataset/image.png")
            info.CRC ^= 1
            with self.assertRaisesRegex(DownloadError, "CRC"):
                extract_zip(remote, info, self.root/"dataset", "bad.png")
            self.assertFalse((self.root/"dataset/bad.png").exists())

    def test_archive_paths_cannot_escape_or_follow_symlink(self):
        for path in ("../bad", "/bad", "C:/bad", "dir\\bad"):
            with self.subTest(path=path), self.assertRaises(DownloadError):
                safe_path(self.root, path)
        outside = self.root.parent/(self.root.name+"-outside")
        try:
            (self.root/"link").symlink_to(outside, target_is_directory=True)
        except OSError:
            if sys.platform == "win32":
                return  # Windows runners may not grant symlink creation privilege.
            raise
        with self.assertRaises(DownloadError):
            safe_path(self.root, "link/bad.png")

    def test_legend_mapping_preserves_void_and_rejects_unknown(self):
        classes = parse_legend("128 64 128 Road\n64 0 128 Car\n0 0 0 Void\n")
        rgb = np.array([[[128,64,128],[0,0,0],[64,0,128]]], np.uint8)
        np.testing.assert_array_equal(color_mask_to_ids(rgb, classes), [[0,2,1]])
        rgb[0,1] = [1,2,3]
        with self.assertRaisesRegex(DownloadError, "absent"):
            color_mask_to_ids(rgb, classes)

    def test_truncated_tgz_keeps_complete_members_and_exact_timestamps(self):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w") as archive:
            for name, payload in [("1305031107.143260.png", b"frame later"),
                                  ("1305031102.175304.png", b"frame earlier")]:
                member = tarfile.TarInfo("rgbd/rgb/"+name)
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
        compressed = gzip.compress(buffer.getvalue())
        result = partial_tum_rgb(compressed[:-8], "rgbd", 2)
        self.assertEqual([entry[0] for entry in result], ["1305031102.175304.png", "1305031107.143260.png"])
        self.assertEqual(timestamp_ns("1305031102.175304"), 1305031102175304000)
        with self.assertRaises(DownloadError):
            timestamp_ns("1305031102.0000000001")

    def test_completed_cache_verifies_sha_before_skip(self):
        metadata = write_file(self.root, "images/frame.png", b"known bytes")
        (self.root/"SOURCE.json").write_text(json.dumps({"complete": True, "files": [metadata]}))
        self.assertTrue(verified_existing(self.root))
        (self.root/"images/frame.png").write_bytes(b"changed")
        with self.assertRaisesRegex(DownloadError, "integrity"):
            verified_existing(self.root)

    def test_only_one_downloader_can_own_a_cache(self):
        with cache_lock(self.root):
            with self.assertRaisesRegex(DownloadError, "Another download"):
                with cache_lock(self.root):
                    self.fail("Second downloader acquired an occupied cache")
        with cache_lock(self.root):
            self.assertTrue((self.root/"dataset-download.lock").exists())

    def test_surround_sampler_pins_calibration_and_four_images_and_reuses_cache(self):
        import cv2
        storage=cv2.FileStorage("",cv2.FILE_STORAGE_WRITE|cv2.FILE_STORAGE_MEMORY|cv2.FILE_STORAGE_FORMAT_YAML)
        for key,value in {"camera_matrix":[[50.,0,32],[0,50,24],[0,0,1]],
                          "dist_coeffs":[0.,0,0,0],"resolution":[64,48],
                          "project_matrix":[[12.,0,100],[0,10,0],[0,0,1]]}.items():
            storage.write(key,np.asarray(value))
        calibration=storage.releaseAndGetString().encode()
        ok,encoded=cv2.imencode('.png',np.full((48,64,3),100,np.uint8));self.assertTrue(ok)
        payloads={'LICENSE':b'generated test fixture'}
        for name in ['front','back','left','right']:
            payloads[f'yaml/{name}.yaml']=calibration
            payloads[f'images/{name}.png']=encoded.tobytes()
        base='https://official.example/avm/'
        item={'id':'surround_test','name':'AVM fixture','format':'surround_avm','sampler':'surround_avm',
              'homepage':base,'license':'generated test','source':{'revision':'test','base_url':base,
              'artifacts':[{'path':name,'bytes':len(body),'sha256':hashlib.sha256(body).hexdigest()} for name,body in payloads.items()]}}
        servers={base+name:RangeServer(body) for name,body in payloads.items()}
        def opener(request,**kwargs):return servers[request.full_url](request)
        with patch('fetch_examples.load_catalog',return_value={'datasets':[item]}),patch('urllib.request.urlopen',side_effect=opener):
            result=fetch_dataset('surround_test',self.root,max_bytes=100000)
            self.assertEqual(result['cameras'],4)
            self.assertEqual(result['downloaded_bytes'],sum(map(len,payloads.values()))+len(payloads))
            source=json.loads((self.root/'surround_test/SOURCE.json').read_text())
            self.assertTrue(source['complete'])
            self.assertFalse(source['synchronization_verified'])
            self.assertEqual(source['canvas_units'],'pixels')
            self.assertEqual(len(source['files']),10)
            cached=fetch_dataset('surround_test',self.root,max_bytes=1)
            self.assertTrue(cached['cached'])
            self.assertEqual(cached['downloaded_bytes'],0)
        # A new cache with a mismatched pin must stay incomplete.
        item['source']['artifacts'][0]['sha256']='0'*64
        with patch('fetch_examples.load_catalog',return_value={'datasets':[item]}),patch('urllib.request.urlopen',side_effect=opener):
            with self.assertRaisesRegex(DownloadError,'SHA256'):
                fetch_dataset('surround_test',self.root/'bad',max_bytes=100000)
        self.assertFalse(json.loads((self.root/'bad/surround_test/SOURCE.json').read_text())['complete'])

    def test_kitti_clock_preserves_nanos_without_timezone_conversion(self):
        self.assertEqual(kitti_timestamp_ns("1970-01-01 00:00:00.000000001"),1)
        a=kitti_timestamp_ns("2011-09-26 13:04:32.345808896")
        b=kitti_timestamp_ns("2011-09-26 13:04:32.449188864")
        self.assertEqual(b-a,103379968)
        self.assertEqual(a%1000000000,345808896)
        for bad in ("2011-09-26 25:00:00.0","2011-09-26 13:04:32.1234567891"):
            with self.subTest(value=bad),self.assertRaises(DownloadError):
                kitti_timestamp_ns(bad)

    @staticmethod
    def zip_bytes(files):
        stream=io.BytesIO()
        with zipfile.ZipFile(stream,"w",compression=zipfile.ZIP_STORED) as archive:
            for name,data in files.items():
                archive.writestr(name,data)
        return stream.getvalue()

    def test_zip_reuse_requires_size_crc_and_does_not_fetch_member(self):
        payload=self.zip_bytes({"camera/frame.png":b"known complete payload"})
        server=RangeServer(payload)
        remote=self.remote(server)
        with zipfile.ZipFile(remote) as archive:
            info=archive.getinfo("camera/frame.png")
            donor=self.root/"old.png"
            donor.write_bytes(b"known complete payload")
            requests=len(server.responses)
            result=reuse_zip_member(remote,info,self.root/"new","image_2/frame.png",donor)
            self.assertTrue(result["reused_local_file"])
            self.assertEqual(len(server.responses),requests)
            donor.write_bytes(b"same length corruption")
            result=reuse_zip_member(remote,info,self.root/"other","image_2/frame.png",donor)
            self.assertIsNone(result)

    def test_cancelled_kitti_job_keeps_verified_frames_and_resumes(self):
        import cv2
        prefix="2011_09_26/drive/image_02/"
        camera_files={}
        rng=np.random.default_rng(4)
        for index in range(3):
            ok,data=cv2.imencode(".png",rng.integers(0,256,(48,64,3),dtype=np.uint8))
            self.assertTrue(ok)
            camera_files[prefix+f"data/{index:010d}.png"]=data.tobytes()
        camera_files[prefix+"timestamps.txt"]=(
            "2011-09-26 13:04:32.345808896\n"
            "2011-09-26 13:04:32.449188864\n"
            "2011-09-26 13:04:32.552435968\n").encode()
        calibration_files={
            "2011_09_26/calib_cam_to_cam.txt":b"P_rect_02:100 0 32 -10 0 101 24 0 0 0 1 0\nS_rect_02:64 48\n",
            "2011_09_26/calib_velo_to_cam.txt":b"R:1 0 0 0 1 0 0 0 1\n",
            "2011_09_26/calib_imu_to_velo.txt":b"R:1 0 0 0 1 0 0 0 1\n"}
        servers={"https://official.example/camera.zip":RangeServer(self.zip_bytes(camera_files)),
                 "https://official.example/calibration.zip":RangeServer(self.zip_bytes(calibration_files))}
        item={"id":"kitti_fixture","name":"KITTI test","format":"kitti_raw",
            "sampler":"kitti_raw","homepage":"https://official.example/",
            "license":"test fixture","license_url":"https://official.example/license",
            "source":{"archive_url":"https://official.example/camera.zip",
                "archive_camera_root":prefix,"frame_count":3,
                "calibration_archive_url":"https://official.example/calibration.zip",
                "calibration_archive_root":"2011_09_26/"}}
        state={"cancel":False}
        def progress(event):
            if event["phase"]=="downloading" and event["files_done"]==1:
                state["cancel"]=True
        def opener(request,**kwargs):
            return servers[request.full_url](request)
        with patch("fetch_examples.load_catalog",return_value={"datasets":[item]}),patch("urllib.request.urlopen",side_effect=opener):
            with self.assertRaises(DownloadCancelled):
                fetch_dataset("kitti_fixture",self.root,progress,lambda:state["cancel"],100000)
            subset=self.root/"kitti_fixture"
            self.assertFalse(json.loads((subset/"SOURCE.json").read_text())["complete"])
            self.assertEqual(len(list((subset/"image_2").glob("*.png"))),1)
            result=fetch_dataset("kitti_fixture",self.root,max_bytes=100000)
            self.assertEqual(result["frames"],3)
            self.assertGreaterEqual(result["reused_files"],5)
            self.assertEqual(result["budget_scope"],"operation")
            source=json.loads((subset/"SOURCE.json").read_text())
            self.assertTrue(source["complete"])
            self.assertTrue(source["consecutive_frames"])
            self.assertEqual(source["camera_view"],"camera02")
            stamps=[int(value) for value in (subset/"timestamps_ns.txt").read_text().splitlines()]
            self.assertEqual(stamps[1]-stamps[0],103379968)
            self.assertEqual(source["timestamps"]["relative_ns"],[0,103379968,206627072])
            self.assertFalse(list(subset.rglob("*.part")))
            # A completed-cache job is independent of earlier transfer totals.
            cached=fetch_dataset("kitti_fixture",self.root,max_bytes=1)
            self.assertTrue(cached["cached"])
            self.assertEqual(cached["downloaded_bytes"],0)


if __name__ == "__main__":
    unittest.main()
