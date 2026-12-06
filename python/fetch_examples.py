#!/usr/bin/env python3
"""Fetch small, traceable dataset subsets without downloading whole archives.

Archive reads require HTTP 206 and exact Content-Range before any body read.
The persistent ledger counts every received archive byte, including probes and
failed partial reads, against a shared budget. Dataset files remain local cache.
"""
from __future__ import annotations

import argparse
import binascii
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import ssl
import struct
import tarfile
import urllib.request
import zipfile
import zlib

import certifi

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CACHE = PROJECT_ROOT / ".cache" / "examples"
DEFAULT_LIMIT = 100_000_000
MAX_MEMBER = 32_000_000


class DownloadError(RuntimeError):
    pass


@contextmanager
def cache_lock(cache):
    """One downloader per cache keeps the persistent transfer cap meaningful."""
    path = Path(cache)/"dataset-download.lock"
    try:
        with path.open("x") as lock:
            lock.write(str(os.getpid())+"\n")
    except FileExistsError as error:
        raise DownloadError(f"Another download owns {path}; an interrupted process may leave this lock") from error
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


class Budget:
    """Persist actual body bytes so re-running cannot silently reset the cap."""
    def __init__(self, path: Path, limit: int = DEFAULT_LIMIT):
        if not 0 < limit <= DEFAULT_LIMIT:
            raise ValueError(f"Byte budget must be 1..{DEFAULT_LIMIT}")
        self.path, self.limit = Path(path), limit
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {
            "schema_version": 1, "body_bytes": 0, "requests": []}
        if (self.data["body_bytes"] < 0 or
                sum(item["received"] for item in self.data["requests"]) != self.data["body_bytes"]):
            raise DownloadError("Transfer ledger byte accounting is inconsistent")
        if self.data["body_bytes"] > limit:
            raise DownloadError("Existing transfer ledger already exceeds this budget")

    @property
    def remaining(self):
        return self.limit - self.data["body_bytes"]

    def check(self, size):
        if size < 0 or size > self.remaining:
            raise DownloadError(f"Transfer budget: {size} requested, {self.remaining} bytes remain")

    def record(self, url, start, requested, received, metadata):
        self.data["body_bytes"] += received
        self.data["limit_bytes"] = self.limit
        self.data["requests"].append({"url": url, "start": start,
            "requested": requested, "received": received, **metadata})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.data, indent=2) + "\n")
        temporary.replace(self.path)


class HTTPRange(io.RawIOBase):
    """Seekable archive view. A server ignoring Range is rejected unread."""
    def __init__(self, url, budget, *, opener=None, timeout=30):
        if not url.startswith("https://"):
            raise ValueError("Dataset downloads require HTTPS")
        self.url, self.budget, self.pos = url, budget, 0
        self.size, self.etag, self.modified = None, None, None
        self.timeout = timeout
        context = ssl.create_default_context(cafile=certifi.where())
        self.opener = opener or (lambda request: urllib.request.urlopen(
            request, context=context, timeout=self.timeout))
        self._fetch(0, 1)  # Determine total length through a verified byte range.

    def _fetch(self, start, count):
        self.budget.check(count)
        headers = {"Range": f"bytes={start}-{start+count-1}",
                   "Accept-Encoding": "identity", "User-Agent": "VisionStudio-dataset-sampler/1"}
        if self.etag and not self.etag.startswith("W/"):
            headers["If-Match"] = self.etag
        request = urllib.request.Request(self.url, headers=headers)
        with self.opener(request) as response:
            match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",
                                 response.headers.get("Content-Range", ""))
            if response.status != 206 or not match:
                raise DownloadError("Server ignored HTTP Range; response body was not read")
            begin, end, total = map(int, match.groups())
            if (begin, end) != (start, start+count-1) or end >= total:
                raise DownloadError("Unexpected HTTP Content-Range; response body was not read")
            if self.size is not None and self.size != total:
                raise DownloadError("Archive length changed during download")
            length = response.headers.get("Content-Length")
            if length is not None and int(length) != count:
                raise DownloadError("Unexpected HTTP Content-Length; response body was not read")
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise DownloadError("Encoded range body unsupported")
            etag = response.headers.get("ETag")
            if self.etag is not None and etag != self.etag:
                raise DownloadError("Archive ETag changed during download")
            self.size, self.etag = total, etag
            self.modified = response.headers.get("Last-Modified")
            chunks, received = [], 0
            try:
                while received < count:
                    block = response.read(min(262144, count-received))
                    if not block:
                        break
                    chunks.append(block)
                    received += len(block)
            finally:
                self.budget.record(self.url, start, count, received,
                    {"status": 206, "content_range": f"bytes {begin}-{end}/{total}",
                     "etag": etag, "last_modified": self.modified})
            if received != count:
                raise DownloadError("Truncated HTTP range response")
            return b"".join(chunks)

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2):
            raise ValueError("Invalid seek mode")
        position = offset if whence == 0 else self.pos+offset if whence == 1 else self.size+offset
        if position < 0:
            raise ValueError("Negative seek")
        self.pos = position
        return position

    def read(self, count=-1):
        count = self.size-self.pos if count < 0 else min(count, self.size-self.pos)
        if count <= 0:
            return b""
        if count > MAX_MEMBER:
            raise DownloadError("Archive read exceeds bounded member size")
        data = self._fetch(self.pos, count)
        self.pos += len(data)
        return data

    def at(self, offset, count):
        self.seek(offset)
        return self.read(count)


def safe_path(root, member):
    path = PurePosixPath(member)
    if path.is_absolute() or ".." in path.parts or "\\" in member or ":" in member:
        raise DownloadError(f"Unsafe archive member: {member}")
    destination = Path(root).joinpath(*path.parts)
    resolved_root = Path(root).resolve()
    if not destination.resolve().is_relative_to(resolved_root):
        raise DownloadError("Archive member escapes output directory")
    return destination


def write_file(root, name, data, *, archive_url=None, member=None):
    destination = safe_path(root, name)
    digest = hashlib.sha256(data).hexdigest()
    if destination.exists() and hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
        raise DownloadError(f"Existing dataset file differs: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)
    return {"path": name, "bytes": len(data), "sha256": digest,
            "archive_url": archive_url, "member": member}


def extract_zip(remote, info, root, name):
    if info.file_size > MAX_MEMBER or info.compress_size > MAX_MEMBER:
        raise DownloadError("ZIP member exceeds bounded size")
    estimate = 30+len(info.filename.encode("utf8"))+len(info.extra)+256+info.compress_size
    data = remote.at(info.header_offset, min(estimate, remote.size-info.header_offset))
    header = struct.unpack("<IHHHHHIIIHH", data[:30])
    if header[0] != 0x04034b50 or header[2] & 1:
        raise DownloadError("Invalid or encrypted ZIP member")
    begin = 30+header[-2]+header[-1]
    end = begin+info.compress_size
    if len(data) < end:
        data += remote.at(info.header_offset+len(data), end-len(data))
    compressed = data[begin:end]
    if info.compress_type == zipfile.ZIP_STORED:
        raw = compressed
    elif info.compress_type == zipfile.ZIP_DEFLATED:
        decoder = zlib.decompressobj(-15)
        try:
            raw = decoder.decompress(compressed, info.file_size+1)
        except zlib.error as error:
            raise DownloadError("Invalid ZIP deflate stream") from error
        if decoder.unconsumed_tail or not decoder.eof:
            raise DownloadError("Invalid or oversized ZIP deflate stream")
    else:
        raise DownloadError("Unsupported ZIP compression")
    if len(raw) != info.file_size or binascii.crc32(raw) & 0xffffffff != info.CRC:
        raise DownloadError("ZIP size/CRC integrity check failed")
    return write_file(root, name, raw, archive_url=remote.url, member=info.filename)


def load_catalog():
    return json.loads((PROJECT_ROOT/"config/datasets.json").read_text())


def json_file(root, name, value):
    return write_file(root, name, (json.dumps(value, indent=2)+"\n").encode())


def verified_existing(root):
    source_path = Path(root)/"SOURCE.json"
    if not source_path.exists():
        return False
    source = json.loads(source_path.read_text())
    for item in source["files"]:
        path = safe_path(root, item["path"])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise DownloadError(f"Cached dataset integrity failed: {path}")
    return source.get("complete", False)


def fetch_file(url, root, name, budget, expected=None):
    destination = safe_path(root, name)
    if destination.is_file() and expected:
        data = destination.read_bytes()
    else:
        remote = HTTPRange(url, budget)
        if remote.size > MAX_MEMBER:
            raise DownloadError("Standalone sample file exceeds bounded size")
        data = remote.at(0, remote.size)
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise DownloadError(f"Pinned sample SHA256 mismatch: {url}")
    metadata = write_file(root, name, data)
    metadata["source_url"] = url
    return metadata


def parse_legend(text):
    classes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 4:
            raise DownloadError("Invalid CamVid color legend")
        color = [int(x) for x in parts[:3]]
        if not all(0 <= value <= 255 for value in color):
            raise DownloadError("Invalid RGB legend value")
        classes.append({"id": len(classes), "name": " ".join(parts[3:]), "color_rgb": color})
    colors = [tuple(item["color_rgb"]) for item in classes]
    if not classes or len(set(colors)) != len(colors) or len(classes) > 255:
        raise DownloadError("CamVid legend must contain unique RGB colors")
    return classes


def color_mask_to_ids(rgb, classes):
    import numpy as np
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise DownloadError("Color annotation must be 8-bit RGB")
    result = np.full(rgb.shape[:2], 255, np.uint8)
    for item in classes:
        selected = np.all(rgb == np.asarray(item["color_rgb"], np.uint8), axis=2)
        result[selected] = item["id"]
    unknown = int(np.count_nonzero(result == 255))
    if unknown:
        raise DownloadError(f"Annotation contains {unknown} pixels absent from the official legend")
    return result


def decoded_image(path):
    import cv2
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise DownloadError(f"Image decode failed: {path}")
    return image


def fetch_camvid(item, cache, budget):
    import cv2
    root = cache/item["id"]
    if verified_existing(root):
        return {"dataset": item["id"], "path": str(root), "cached": True}
    settings, files = item["source"], []
    expected = settings.get("expected_sha256", {})
    base = settings["base_url"]
    legend = settings["legend"]
    files.append(fetch_file(base+legend, root, "source/label_colors.txt", budget, expected.get(legend)))
    classes = parse_legend((root/"source/label_colors.txt").read_text())
    files.append(json_file(root, "classes.json", {"source": base+legend,
        "mapping": "Class ID is zero-based original label_colors.txt row number; no train-ID remapping",
        "classes": classes}))
    shapes = []
    for stem in settings["stems"]:
        for suffix, folder in [("", "images"), ("_L", "labels_color")]:
            relative = "pr/"+stem+suffix+".png"
            files.append(fetch_file(base+relative, root, folder+"/"+stem+".png", budget, expected.get(relative)))
        image = decoded_image(root/"images"/(stem+".png"))
        color = decoded_image(root/"labels_color"/(stem+".png"))
        if image.shape != color.shape or image.ndim != 3 or image.shape[2] != 3:
            raise DownloadError("CamVid image and color mask dimensions differ")
        mask = color_mask_to_ids(cv2.cvtColor(color, cv2.COLOR_BGR2RGB), classes)
        ok, encoded = cv2.imencode(".png", mask)
        if not ok:
            raise DownloadError("Class-ID PNG encoding failed")
        files.append(write_file(root, "masks/"+stem+".png", encoded.tobytes()))
        shapes.append({"stem": stem, "width": image.shape[1], "height": image.shape[0]})
    source = {"schema_version": 1, "checked_at": "2026-12-06", "complete": True,
        "dataset": "CamVid official sample frames", "dataset_format": "camvid",
        "official_page": item["homepage"], "license": item["license"],
        "citation": "G. J. Brostow, J. Fauqueur, R. Cipolla. Semantic Object Classes in Video: A High-Definition Ground Truth Database. Pattern Recognition Letters, 2009. Also Brostow, Shotton, Fauqueur, Cipolla, ECCV 2008.",
        "independent_samples": True, "temporal_sequence": False,
        "vo_supported": False, "timestamps_available": False,
        "calibration_available": False, "image_dimensions": shapes,
        "annotation_kind": "ground_truth", "classes": classes,
        "mask_conversion": "Lossless RGB equality against official 32-row legend; unknown colors are rejected; 8-bit IDs preserve legend order and Void=30. Original RGB annotations retained.",
        "stems": settings["stems"], "files": files,
        "publication": "Local ignored test fixtures; source images and labels are not bundled or committed."}
    json_file(root, "SOURCE.json", source)
    return {"dataset": item["id"], "path": str(root), "frames": len(shapes), "classes": len(classes)}


def timestamp_ns(value):
    try:
        number = Decimal(value)*1_000_000_000
    except InvalidOperation as error:
        raise DownloadError("Invalid decimal timestamp") from error
    if not number.is_finite() or number != number.to_integral_value():
        raise DownloadError("Timestamp is not representable as exact nanoseconds")
    return int(number)


def partial_tum_rgb(prefix, archive_root, maximum):
    """Read complete RGB members in a deliberately truncated gzip prefix."""
    decoder = zlib.decompressobj(16+zlib.MAX_WBITS)
    try:
        uncompressed = decoder.decompress(prefix, 64_000_000)
    except zlib.error as error:
        raise DownloadError("Invalid TUM gzip prefix") from error
    if decoder.unconsumed_tail:
        raise DownloadError("TGZ prefix expands beyond 64MB bound")
    selected = []
    try:
        archive = tarfile.open(fileobj=io.BytesIO(uncompressed), mode="r|")
        for member in archive:
            safe_path(Path("/dataset"), member.name)
            relative = PurePosixPath(member.name)
            if (len(relative.parts) != 3 or relative.parts[:2] != (archive_root, "rgb")
                    or relative.suffix != ".png" or not member.isfile()):
                continue
            if member.size > MAX_MEMBER:
                raise DownloadError("TUM image exceeds bounded member size")
            timestamp_ns(relative.stem)
            data = archive.extractfile(member).read()
            if len(data) != member.size:
                break
            selected.append((relative.name, data, member.name))
            if len(selected) >= maximum:
                break
    except tarfile.ReadError:
        # Truncation after a complete member is the intentional prefix boundary.
        pass
    if not selected:
        raise DownloadError("No complete RGB PNG in the bounded TUM prefix")
    return sorted(selected, key=lambda entry: timestamp_ns(PurePosixPath(entry[0]).stem))


def fetch_tum(item, cache, budget):
    root = cache/item["id"]
    if verified_existing(root):
        return {"dataset": item["id"], "path": str(root), "cached": True}
    settings, files = item["source"], []
    count = settings["prefix_bytes"]
    if not 0 < count <= MAX_MEMBER:
        raise DownloadError("Invalid bounded TGZ prefix size")
    prefix_path = cache/"tum-fr1-xyz-prefix.gz.part"
    prefix = prefix_path.read_bytes() if prefix_path.exists() else b""
    if len(prefix) > count:
        prefix = prefix[:count]
    if len(prefix) < count:
        remote = HTTPRange(settings["archive_url"], budget)
        prefix += remote.at(len(prefix), count-len(prefix))
        prefix_path.write_bytes(prefix)
    expected = settings.get("prefix_sha256")
    if expected and hashlib.sha256(prefix).hexdigest() != expected:
        raise DownloadError("Pinned TUM prefix SHA256 mismatch")
    frames = partial_tum_rgb(prefix, settings["archive_root"], settings["max_frames"])
    dimensions, rows = [], []
    for name, data, member in frames:
        files.append(write_file(root, "rgb/"+name, data,
            archive_url=settings["archive_url"], member=member))
        image = decoded_image(root/"rgb"/name)
        dimensions.append(tuple(image.shape[:2]))
        rows.append((PurePosixPath(name).stem, "rgb/"+name))
    if set(dimensions) != {(480, 640)}:
        raise DownloadError("Unexpected TUM camera dimensions")
    rgb_index = "# Derived subset index; original timestamp strings are PNG basenames.\n"
    rgb_index += "# These archive-prefix samples are not guaranteed consecutive frames.\n"
    rgb_index += "".join(stamp+" "+name+"\n" for stamp, name in rows)
    files.append(write_file(root, "rgb.txt", rgb_index.encode()))
    files.append(fetch_file(settings["groundtruth_url"], root, "groundtruth.txt", budget,
        settings.get("groundtruth_sha256")))
    calibration = {"width": 640, "height": 480, "model": "pinhole",
        "K": [[517.3, 0., 318.6], [0., 516.5, 255.3], [0., 0., 1.]],
        "D": [.2624, -.9531, -.0054, .0026, 1.1633],
        "calibration_source": settings["formats_url"],
        "calibration_kind": "published_freiburg1_rgb", "intrinsics_calibrated": True,
        "depth_scale": 5000., "note": "Published FR1 RGB intrinsics and distortion; explicitly undistort RGB before pinhole VO. Depth pixels are not supplied in this subset."}
    files.append(json_file(root, "calibration.json", calibration))
    files.append(json_file(root, "source/ros_default_calibration.json", {
        "width": 640, "height": 480, "model": "pinhole",
        "K": [[525., 0., 319.5], [0., 525., 239.5], [0., 0., 1.]],
        "D": [0., 0., 0., 0., 0.], "intrinsics_calibrated": False,
        "calibration_kind": "official_recommended_nominal_for_registered_depth",
        "calibration_source": settings["formats_url"],
        "note": "Separate upstream nominal recommendation; not the active RGB calibration."}))
    source = {"schema_version": 1, "checked_at": "2026-12-06", "complete": True,
        "dataset": "TUM RGB-D Freiburg1 xyz / RGB-only prefix", "dataset_format": "tum_rgbd",
        "official_page": item["homepage"], "license": item["license"],
        "license_url": item["license_url"],
        "citation": "J. Sturm, N. Engelhard, F. Endres, W. Burgard, D. Cremers. A Benchmark for the Evaluation of RGB-D SLAM Systems. IROS 2012.",
        "temporal_sequence": True, "independent_samples": False,
        "timestamps_available": True, "consecutive_frames": False,
        "rgb_index_kind": "Derived subset index from exact original PNG timestamp basenames, sorted numerically; original full rgb.txt was not downloaded.",
        "timestamp_basis": "Original decimal seconds since Unix epoch; exact ns parsed with Decimal before relative conversion.",
        "timestamps_ns": [timestamp_ns(stamp) for stamp, _ in rows],
        "depth_reference_exists": True, "depth_payload_available": False,
        "depth_note": "Depth members occur beyond the selected archive prefix. No depth.txt with missing files is created. Original dataset depth PNG units are 1/5000m, 0 invalid; no extra1.035 scaling should be applied upstream.",
        "groundtruth": "Original separate official groundtruth.txt; T_world_color_camera, translation meters, quaternion xyzw, original epoch-second timestamps. Poses are not silently associated, aligned or converted into ego ground truth.",
        "calibration_source": settings["formats_url"],
        "sampling": {"archive_url": settings["archive_url"], "prefix_bytes": count,
            "prefix_sha256": hashlib.sha256(prefix).hexdigest(), "selected_rgb": len(rows),
            "full_archive_downloaded": False, "gzip_end_crc_available": False,
            "note": "Only complete PNG members in the compressed prefix are kept. This subset is for format/preview debugging, not a trajectory quality benchmark."},
        "files": files, "publication": "Local ignored test fixtures; original data not bundled or committed."}
    json_file(root, "SOURCE.json", source)
    return {"dataset": item["id"], "path": str(root), "frames": len(rows), "depth_payload": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="all", help="Dataset id from config/datasets.json, or all")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_LIMIT,
                        help="Persistent shared transfer cap, at most 100000000 bytes")
    parser.add_argument("--list", action="store_true", help="List supported samplers without network access")
    args = parser.parse_args(argv)
    if args.list:
        for item in load_catalog()["datasets"]:
            print(f'{item["id"]}: {item["name"]} ({item["status"]})')
        return 0
    catalog = load_catalog()["datasets"]
    samplers = {"camvid": fetch_camvid, "tum_prefix": fetch_tum}
    selected = [item for item in catalog if item.get("sampler") in samplers]
    if args.dataset != "all":
        selected = [item for item in selected if item["id"] == args.dataset]
    if not selected:
        raise DownloadError("No executable sampler for that id; use --list and consult docs/datasets.md")
    cache = args.cache.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    with cache_lock(cache):
        budget = Budget(cache/"extended-download-ledger.json", args.max_bytes)
        for item in selected:
            result = samplers[item["sampler"]](item, cache, budget)
            print(json.dumps({**result, "total_body_bytes": budget.data["body_bytes"],
                              "body_limit_bytes": budget.limit}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DownloadError, OSError, ValueError) as error:
        raise SystemExit(f"Dataset download stopped: {error}")
