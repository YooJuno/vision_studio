import gzip
import io
import json
from pathlib import Path
import re
import sys
import tarfile
import tempfile
import unittest
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"python"))
from fetch_examples import (Budget, DownloadError, HTTPRange, cache_lock, color_mask_to_ids,
    extract_zip, parse_legend, partial_tum_rgb, safe_path, timestamp_ns,
    verified_existing, write_file)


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

    def test_budget_persists_and_rejects_before_network(self):
        server = RangeServer(b"0123456789")
        remote = self.remote(server)
        self.assertEqual(remote.at(0, 4), b"0123")
        resumed = Budget(self.root/"ledger.json", 5)
        self.assertEqual(resumed.remaining, 0)
        with self.assertRaisesRegex(DownloadError, "budget"):
            resumed.check(1)
        remote.budget = resumed
        calls = len(server.responses)
        with self.assertRaises(DownloadError):
            remote.at(4, 1)
        self.assertEqual(len(server.responses), calls)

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


if __name__ == "__main__":
    unittest.main()
