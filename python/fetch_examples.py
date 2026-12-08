#!/usr/bin/env python3
"""Fetch small, traceable dataset subsets without downloading whole archives.

Archive reads require HTTP 206 and exact Content-Range before any body read.
Each operation has a finite transfer budget. The persistent ledger retains
received archive bytes for audit; previous operations do not consume a new
operation's allowance. Dataset files remain local cache.
"""
from __future__ import annotations

import argparse
import binascii
from contextlib import contextmanager
import datetime as dt
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import ssl
import sys
import struct
import tarfile
import time
import urllib.request
import uuid
import zipfile
import zlib

import certifi
from studio_paths import RESOURCE_ROOT, STATE_ROOT

if __name__=="__main__":
    sys.modules.setdefault("fetch_examples",sys.modules[__name__])

PROJECT_ROOT = RESOURCE_ROOT
DEFAULT_CACHE = STATE_ROOT / ".cache" / "examples"
DEFAULT_LIMIT = 160_000_000
MAX_LIMIT = 2_000_000_000
MAX_MEMBER = 32_000_000


class DownloadError(RuntimeError):
    pass


class DownloadCancelled(DownloadError):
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
    """Per-operation cap with persistent transfer audit and UI callbacks."""
    def __init__(self, path: Path, limit: int = DEFAULT_LIMIT, *,
                 dataset_id="", progress=None, cancel=None):
        if not isinstance(limit,int) or isinstance(limit,bool) or not 0 < limit <= MAX_LIMIT:
            raise ValueError(f"Byte budget must be an integer in 1..{MAX_LIMIT}")
        self.path, self.limit = Path(path), limit
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {
            "schema_version": 1, "body_bytes": 0, "requests": []}
        if (self.data["body_bytes"] < 0 or
                sum(item["received"] for item in self.data["requests"]) != self.data["body_bytes"]):
            raise DownloadError("Transfer ledger byte accounting is inconsistent")
        self.initial_bytes = self.data["body_bytes"]
        self.operation_id = uuid.uuid4().hex
        self.progress_callback, self.cancel_callback = progress, cancel
        self.context = {"dataset_id":dataset_id,"phase":"starting","message":"Preparing dataset",
                        "files_done":0,"files_total":0,"current_file":""}

    @property
    def bytes_done(self):
        return self.data["body_bytes"]-self.initial_bytes

    @property
    def remaining(self):
        return self.limit-self.bytes_done

    def checkpoint(self):
        if self.cancel_callback is not None and self.cancel_callback():
            raise DownloadCancelled("Dataset download cancelled")

    def emit(self, *, pending_received=0, **updates):
        self.context.update(updates)
        if self.progress_callback is not None:
            received = self.bytes_done+pending_received
            self.progress_callback({**self.context,"bytes_done":received,
                "max_bytes":self.limit,"bytes_remaining":self.limit-received,
                "budget_scope":"operation","operation_id":self.operation_id})

    def check(self, size):
        self.checkpoint()
        if size < 0 or size > self.remaining:
            raise DownloadError(f"Transfer budget: {size} requested, {self.remaining} bytes remain")

    def record(self, url, start, requested, received, metadata):
        self.data["body_bytes"] += received
        self.data["schema_version"] = 2
        self.data["limit_bytes"] = self.limit
        self.data["budget_scope"] = "operation"
        self.data["last_operation"] = {"id":self.operation_id,"received":self.bytes_done,
                                       "max_bytes":self.limit}
        self.data["requests"].append({"url": url, "start": start,
            "requested": requested, "received": received,
            "operation_id":self.operation_id, **metadata})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.data, indent=2) + "\n")
        for attempt in range(4):
            try:
                temporary.replace(self.path)
                break
            except PermissionError:
                if sys.platform != "win32" or attempt == 3:
                    raise
                # A reader can temporarily deny replacement on Windows. Persist
                # bytes already received before processing a pending cancellation.
                cancelling = self.cancel_callback is not None and self.cancel_callback()
                time.sleep(.01 if cancelling else .025 * (attempt + 1))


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

    def _fetch(self, start, count, *, budget=None):
        operation = self.budget if budget is None else budget
        operation.check(count)
        operation.emit(phase="downloading")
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
            modified = response.headers.get("Last-Modified")
            if budget is None:
                self.size, self.etag, self.modified = total, etag, modified
            chunks, received = [], 0
            try:
                while received < count:
                    operation.checkpoint()
                    block = response.read(min(262144, count-received))
                    if not block:
                        break
                    chunks.append(block)
                    received += len(block)
                    operation.emit(pending_received=received)
                    operation.checkpoint()
            finally:
                operation.record(self.url, start, count, received,
                    {"status": 206, "content_range": f"bytes {begin}-{end}/{total}",
                     "etag": etag, "last_modified": modified})
            if received != count:
                raise DownloadError("Truncated HTTP range response")
            operation.checkpoint()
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

    def fetch_range(self, offset, count, *, budget):
        """Read an exact bounded range without mutating the archive cursor."""
        if not (0 < count <= MAX_MEMBER and 0 <= offset <= self.size - count):
            raise DownloadError("Invalid bounded archive range")
        return self._fetch(offset, count, budget=budget)


def safe_path(root, member):
    path = PurePosixPath(member)
    if path.is_absolute() or ".." in path.parts or "\\" in member or ":" in member:
        raise DownloadError(f"Unsafe archive member: {member}")
    destination = Path(root).joinpath(*path.parts)
    resolved_root = Path(root).resolve()
    if not destination.resolve().is_relative_to(resolved_root):
        raise DownloadError("Archive member escapes output directory")
    return destination


def write_file(root, name, data, *, archive_url=None, member=None, replace=False):
    destination = safe_path(root, name)
    digest = hashlib.sha256(data).hexdigest()
    if destination.exists() and not replace and hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
        raise DownloadError(f"Existing dataset file differs: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name+".part")
    temporary.write_bytes(data)
    temporary.replace(destination)
    return {"path": name, "bytes": len(data), "sha256": digest,
            "archive_url": archive_url, "member": member}


def extract_zip(remote, info, root, name):
    remote.budget.checkpoint()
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
    remote.budget.checkpoint()
    return write_file(root, name, raw, archive_url=remote.url, member=info.filename, replace=True)


def load_catalog():
    catalog=json.loads((PROJECT_ROOT/"config/datasets.json").read_text(encoding="utf-8"))
    extra=PROJECT_ROOT/"config/additional_datasets.json"
    if extra.is_file():catalog["datasets"].extend(json.loads(extra.read_text(encoding="utf-8"))["datasets"])
    return catalog


def json_file(root, name, value, *, replace=False):
    return write_file(root, name, (json.dumps(value, indent=2)+"\n").encode(), replace=replace)


def verified_existing(root, budget=None):
    source_path = Path(root)/"SOURCE.json"
    if not source_path.exists():
        return False
    source = json.loads(source_path.read_text())
    files=source.get("files",[])
    for index,item in enumerate(files):
        if budget is not None:
            budget.checkpoint()
            budget.emit(phase="validating",message="Checking cached files",
                        files_done=index,files_total=len(files),current_file=item["path"])
        path = safe_path(root, item["path"])
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise DownloadError(f"Cached dataset integrity failed: {path}")
    return source.get("complete", False)


def mark_incomplete(item,root):
    json_file(root,"SOURCE.json",{"schema_version":1,"complete":False,
        "dataset":item["name"],"dataset_format":item["format"],
        "independent_samples":item["format"]=="camvid","files":[],
        "official_page":item["homepage"],"note":"Download is incomplete; do not open as a temporal sequence."},replace=True)


def fetch_file(url, root, name, budget, expected=None):
    budget.checkpoint()
    budget.emit(current_file=name,message="Fetching sample file")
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
    budget.checkpoint()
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
    from studio_core import read_image
    image = read_image(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise DownloadError(f"Image decode failed: {path}")
    return image


def fetch_camvid(item, cache, budget):
    import cv2
    root = cache/item["id"]
    if verified_existing(root,budget):
        return {"dataset": item["id"], "path": str(root), "cached": True}
    mark_incomplete(item,root)
    budget.emit(files_done=0,files_total=len(item["source"]["stems"]),phase="downloading")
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
        budget.checkpoint()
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
        budget.emit(files_done=len(shapes),message="Prepared image and semantic ground truth")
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
    budget.checkpoint()
    json_file(root, "SOURCE.json", source,replace=True)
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
    if verified_existing(root,budget):
        return {"dataset": item["id"], "path": str(root), "cached": True}
    mark_incomplete(item,root)
    budget.emit(files_done=0,files_total=item["source"]["max_frames"],phase="downloading")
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
        budget.checkpoint()
        files.append(write_file(root, "rgb/"+name, data,
            archive_url=settings["archive_url"], member=member))
        image = decoded_image(root/"rgb"/name)
        dimensions.append(tuple(image.shape[:2]))
        rows.append((PurePosixPath(name).stem, "rgb/"+name))
        budget.emit(files_done=len(rows),current_file="rgb/"+name,message="Prepared RGB sample")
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
    budget.checkpoint()
    json_file(root, "SOURCE.json", source,replace=True)
    return {"dataset": item["id"], "path": str(root), "frames": len(rows), "depth_payload": False}


def kitti_timestamp_ns(value):
    """Keep KITTI's recorded wall clock exactly, without assigning a timezone."""
    match=re.fullmatch(r"(\d{4}-\d{2}-\d{2}) (\d{2}):(\d{2}):(\d{2})\.(\d{1,9})",value.strip())
    if not match:
        raise DownloadError("Invalid KITTI camera timestamp")
    date,hour,minute,second,fraction=match.groups()
    hour,minute,second=map(int,(hour,minute,second))
    if hour>=24 or minute>=60 or second>=60:
        raise DownloadError("Invalid KITTI camera clock value")
    days=(dt.date.fromisoformat(date)-dt.date(1970,1,1)).days
    return ((days*86400+hour*3600+minute*60+second)*1_000_000_000+int(fraction.ljust(9,"0")))


def zip_metadata(root,name,data,url,info):
    result=write_file(root,name,data,archive_url=url,member=info.filename,replace=True)
    result["crc32"]=f"{info.CRC:08x}"
    return result


def reuse_zip_member(remote,info,root,name,donor=None):
    """Reuse completed files only when original ZIP size and CRC both agree."""
    candidates=[safe_path(root,name)]
    if donor is not None:
        candidates.append(Path(donor))
    for candidate in candidates:
        remote.budget.checkpoint()
        if not candidate.is_file() or candidate.stat().st_size!=info.file_size:
            continue
        data=candidate.read_bytes()
        if binascii.crc32(data)&0xffffffff!=info.CRC:
            continue
        result=zip_metadata(root,name,data,remote.url,info)
        result["reused_local_file"]=True
        return result
    return None


def kitti_member(remote,archive,member,root,name,donor=None):
    info=archive.getinfo(member)
    reused=reuse_zip_member(remote,info,root,name,donor)
    if reused is not None:
        return reused
    result=extract_zip(remote,info,root,name)
    result["crc32"]=f"{info.CRC:08x}"
    return result


def parse_calibration(path):
    values={}
    for line in Path(path).read_text().splitlines():
        if ":" not in line:
            continue
        key,value=line.split(":",1)
        try:
            values[key]=[float(token) for token in value.split()]
        except ValueError:
            continue
    return values


def fetch_kitti_raw(item,cache,budget):
    root=cache/item["id"]
    if verified_existing(root,budget):
        return {"dataset":item["id"],"path":str(root),"cached":True}
    mark_incomplete(item,root)
    settings=item["source"]
    count=settings["frame_count"]
    if not isinstance(count,int) or not 2<=count<=120:
        raise DownloadError("KITTI sampler supports 2..120 consecutive frames")
    budget.emit(phase="metadata",files_done=0,files_total=count,
        current_file="camera archive index",message="Reading official KITTI archive directory")
    remote=HTTPRange(settings["archive_url"],budget)
    if settings.get("archive_bytes",remote.size)!=remote.size:
        raise DownloadError("KITTI archive size differs from the checked source")
    if settings.get("archive_etag",remote.etag)!=remote.etag:
        raise DownloadError("KITTI archive ETag differs from the checked source")
    archive=zipfile.ZipFile(remote)
    prefix=settings["archive_camera_root"]
    start=settings.get("start_frame",0)
    stems=[f"{index:010d}" for index in range(start,start+count)]
    infos=[archive.getinfo(prefix+"data/"+stem+".png") for stem in stems]
    estimated=sum(info.compress_size+len(info.filename.encode())+512 for info in infos)+20000
    budget.emit(estimated_remaining_bytes=estimated,message="Preparing calibration and camera timestamps")
    donor=cache/"kitti_raw_0005"
    files=[]
    budget.emit(current_file="source/image_02_timestamps.txt")
    files.append(kitti_member(remote,archive,prefix+"timestamps.txt",root,
        "source/image_02_timestamps.txt",donor/"source/image_02_timestamps.txt"))
    cal_remote=HTTPRange(settings["calibration_archive_url"],budget)
    cal_archive=zipfile.ZipFile(cal_remote)
    for filename in ("calib_cam_to_cam.txt","calib_velo_to_cam.txt","calib_imu_to_velo.txt"):
        budget.emit(current_file="source/"+filename,message="Preparing original KITTI calibration")
        files.append(kitti_member(cal_remote,cal_archive,settings["calibration_archive_root"]+filename,
            root,"source/"+filename,donor/"source"/filename))
    cal_archive.close()
    all_timestamps=(root/"source/image_02_timestamps.txt").read_text().splitlines()
    indices=[int(stem) for stem in stems]
    if len(all_timestamps)<=indices[-1]:
        raise DownloadError("Original camera timestamps do not cover the selected prefix")
    original_timestamps=[all_timestamps[index] for index in indices]
    absolute_ns=[kitti_timestamp_ns(stamp) for stamp in original_timestamps]
    if not all(b>a for a,b in zip(absolute_ns,absolute_ns[1:])):
        raise DownloadError("KITTI camera timestamps must increase")
    relative_ns=[stamp-absolute_ns[0] for stamp in absolute_ns]
    dimensions=None
    for index,(stem,info) in enumerate(zip(stems,infos)):
        budget.checkpoint()
        name="image_2/"+stem+".png"
        budget.emit(phase="downloading",files_done=index,files_total=count,
            current_file=name,message=f"Preparing consecutive camera frame {index+1}/{count}")
        files.append(kitti_member(remote,archive,info.filename,root,name,donor/name))
        image=decoded_image(root/name)
        shape=tuple(image.shape[:2])
        if dimensions is None:
            dimensions=shape
        if shape!=dimensions or image.ndim!=3 or image.shape[2]!=3:
            raise DownloadError("KITTI camera dimensions changed inside the selected sequence")
        budget.emit(files_done=index+1)
    archive.close()
    budget.checkpoint()
    budget.emit(phase="validating",message="Writing exact timestamps and rectified camera calibration",
                current_file="timestamps_ns.txt")
    files.append(write_file(root,"timestamps_ns.txt",("\n".join(map(str,absolute_ns))+"\n").encode(),replace=True))
    relative_seconds="".join(f"{value//1_000_000_000}.{value%1_000_000_000:09d}\n" for value in relative_ns)
    files.append(write_file(root,"times.txt",relative_seconds.encode(),replace=True))
    values=parse_calibration(root/"source/calib_cam_to_cam.txt")
    projection=values.get("P_rect_02",[])
    if len(projection)!=12:
        raise DownloadError("Official rectified camera02 calibration is missing P_rect_02")
    height,width=dimensions
    if values.get("S_rect_02")!=[float(width),float(height)]:
        raise DownloadError("KITTI calibration resolution differs from selected images")
    calibration={"width":width,"height":height,"model":"pinhole",
        "K":[projection[offset:offset+3] for offset in (0,4,8)],
        "D":[0.,0.,0.,0.,0.],"P_rect_02":[projection[offset:offset+4] for offset in (0,4,8)],
        "calibration_source":"source/calib_cam_to_cam.txt:P_rect_02",
        "intrinsics_calibrated":True,
        "note":"Official synced+rectified camera02 frames. K is from P_rect_02; images are already undistorted. Original daily stereo/IMU/Velodyne extrinsics are retained, but those sensor payloads are absent."}
    files.append(json_file(root,"calibration.json",calibration,replace=True))
    source={"schema_version":1,"checked_at":"2026-12-06","complete":True,
        "dataset":"KITTI Raw 2011_09_26_drive_0005 / consecutive camera02 prefix",
        "dataset_format":"kitti_raw","camera_view":"camera02","frame_count":count,
        "official_page":item["homepage"],"license":item["license"],"license_url":item["license_url"],
        "citation":"A. Geiger, P. Lenz, C. Stiller, R. Urtasun. Vision meets Robotics: The KITTI Dataset. IJRR2013.",
        "stems":stems,"image_dimensions":{"width":width,"height":height},
        "temporal_sequence":True,"independent_samples":False,"consecutive_frames":True,
        "timestamps_available":True,"vo_supported":True,"calibration_available":True,
        "timestamp_domain":"KITTI recorded wall-clock, timezone unspecified",
        "timestamps":{"original_file":"source/image_02_timestamps.txt",
            "selected_indices":indices,"selected_original":original_timestamps,
            "ns_file":"timestamps_ns.txt","timestamps_ns":absolute_ns,"relative_ns":relative_ns,
            "times_file":"times.txt","first_original":original_timestamps[0],
            "basis":"Exact recorded Gregorian wall-clock converted to Unix-origin nanosecond integers with no timezone assigned; this is not an assertion of UTC.",
            "relative_conversion":"Exact integer subtraction from first selected camera frame; times.txt has 9 decimal places."},
        "sampling":{"archive_url":remote.url,"archive_etag":remote.etag,"archive_bytes":remote.size,
            "start_frame":indices[0],"frame_count":count,"full_archive_downloaded":False,
            "last_operation_body_bytes":budget.bytes_done},
        "annotations":"No object labels, semantic masks, ego pose, IMU or LiDAR payload in this camera-only subset.",
        "files":files,"publication":"Local ignored dataset files only; original images/calibration/timestamps are not bundled or committed."}
    budget.checkpoint()
    json_file(root,"SOURCE.json",source,replace=True)
    return {"dataset":item["id"],"path":str(root),"frames":count,
        "duration_s":relative_ns[-1]/1e9,"reused_files":sum(bool(entry.get("reused_local_file")) for entry in files)}


def fetch_surround(item,cache,budget):
    """Pinned four-view still example, original calibration and MIT notice."""
    root=cache/item["id"]
    if verified_existing(root,budget):
        return {"dataset":item["id"],"path":str(root),"frames":1,"cached":True}
    mark_incomplete(item,root)
    artifacts=item["source"]["artifacts"]
    budget.emit(phase="downloading",files_done=0,files_total=len(artifacts)+1)
    files=[]
    for index,artifact in enumerate(artifacts):
        budget.checkpoint()
        record=fetch_file(item["source"]["base_url"]+artifact["path"],root,
            artifact["path"],budget,artifact["sha256"])
        if record["bytes"]!=artifact["bytes"]:
            raise DownloadError("Pinned AVM example size mismatch")
        files.append(record)
        budget.emit(files_done=index+1)
    # Supplied homographies target the upstream rectangular ground canvas.
    layout={"front":([0,0,1200,550],0),"back":([0,1050,1200,550],180),
            "left":([0,0,500,1600],270),"right":([700,0,500,1600],90)}
    manifest={"schema_version":1,"kind":"surround_avm","name":item["name"],
        "canvas":{"width":1200,"height":1600,"units":"pixels","vehicle_rect":[500,550,700,1050]},
        "cameras":[{"id":name,"model":"opencv_fisheye","calibration":f"yaml/{name}.yaml",
            "roi":roi,"rotation_deg":rotation} for name,(roi,rotation) in layout.items()],
        "frames":[{"images":{name:f"images/{name}.png" for name in layout}}],
        "provenance":{"revision":item["source"]["revision"],"repository":item["homepage"],
            "layout_source":item["source"]["base_url"]+"surround_view/param_settings.py",
            "timing":"Supplied four-camera example group; no capture timestamps or verified synchronization"}}
    files.append(json_file(root,"surround.json",manifest,replace=True))
    budget.emit(phase="validating",message="Checking four images, camera models and ground projection",files_done=len(files))
    from studio_surround import SurroundSource
    source=SurroundSource(root)
    source.frame(0)
    if any(not camera.valid.any() for camera in source.cameras.values()):
        raise DownloadError("AVM example has a camera without valid ground coverage")
    complete={"schema_version":1,"complete":True,"dataset":item["name"],
        "dataset_format":"surround_avm","official_page":item["homepage"],"license":item["license"],
        "source_revision":item["source"]["revision"],"frame_count":1,"camera_count":4,
        "independent_samples":True,"temporal_sequence":False,"timestamps_available":False,
        "synchronization_verified":False,"vo_supported":False,"calibration_available":True,
        "calibration_kind":"Original per-camera fisheye K,D,scale,shift and planar homographies; not metric extrinsics",
        "geometry_source":"calibrated_ground_plane_projection","canvas_units":"pixels",
        "files":files,"publication":"Ignored local cache; retain original LICENSE and provenance"}
    budget.checkpoint()
    json_file(root,"SOURCE.json",complete,replace=True)
    return {"dataset":item["id"],"path":str(root),"frames":1,"cameras":4}


def fetch_stereo(item,cache,budget):
    from studio_sample_tools import fetch_kitti_stereo
    return fetch_kitti_stereo(item,cache,budget)


def fetch_redwood(item,cache,budget):
    from studio_sample_tools import fetch_redwood_rgbd
    return fetch_redwood_rgbd(item,cache,budget)


def fetch_fountain(item,cache,budget):
    from studio_fountain_sample import fetch_fountain_rgbd
    return fetch_fountain_rgbd(item,cache,budget)


def fetch_tum_office(item,cache,budget):
    from studio_tum_sample import fetch_tum_rgbd
    return fetch_tum_rgbd(item,cache,budget)


SAMPLERS={"camvid":fetch_camvid,"tum_prefix":fetch_tum,"kitti_raw":fetch_kitti_raw,"surround_avm":fetch_surround,
          "kitti_stereo":fetch_stereo,"redwood_rgbd":fetch_redwood,"fountain_rgbd":fetch_fountain,
          "tum_fr3_long_office":fetch_tum_office}


def fetch_dataset(dataset_id,cache=DEFAULT_CACHE,progress=None,cancel=None,max_bytes=DEFAULT_LIMIT):
    """App entry point; progress receives dicts, cancel() raises DownloadCancelled.

    Cancellation is checked before requests, every 256KiB body chunk and file
    stages. Completed files remain reusable. max_bytes applies to this call.
    """
    selected=[item for item in load_catalog()["datasets"] if item.get("sampler") in SAMPLERS]
    if dataset_id!="all":
        selected=[item for item in selected if item["id"]==dataset_id]
    if not selected:
        raise DownloadError("No executable sampler for that id; use --list and consult docs/datasets.md")
    cache=Path(cache).expanduser().resolve()
    cache.mkdir(parents=True,exist_ok=True)
    with cache_lock(cache):
        budget=Budget(cache/"extended-download-ledger.json",max_bytes,
            dataset_id=dataset_id,progress=progress,cancel=cancel)
        results=[]
        try:
            budget.checkpoint()
            for item in selected:
                budget.emit(dataset_id=item["id"],phase="starting",files_done=0,files_total=0,
                            current_file="",message="Preparing "+item["name"])
                result=SAMPLERS[item["sampler"]](item,cache,budget)
                if "frames" not in result:
                    source=json.loads((Path(result["path"])/"SOURCE.json").read_text())
                    result["frames"]=source.get("frame_count",len(source.get("stems",[])) or
                        source.get("sampling",{}).get("selected_rgb",0))
                results.append(result)
                budget.emit(phase="complete",message="Dataset ready",
                            files_done=result["frames"],files_total=result["frames"],current_file="")
        except DownloadCancelled:
            budget.emit(phase="cancelled",message="Cancelled; completed sample files can be reused")
            raise
        except (DownloadError,OSError,ValueError):
            budget.emit(phase="error",message="Dataset preparation stopped")
            raise
        result=results[0] if len(results)==1 else {"dataset":"all","datasets":results}
        return {**result,"downloaded_bytes":budget.bytes_done,"total_body_bytes":budget.data["body_bytes"],
                "max_bytes":budget.limit,"budget_scope":"operation","operation_id":budget.operation_id}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="all", help="Dataset id from config/datasets.json, or all")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_LIMIT,
                        help=f"Transfer cap for this operation; at most {MAX_LIMIT} bytes")
    parser.add_argument("--list", action="store_true", help="List supported samplers without network access")
    args = parser.parse_args(argv)
    if args.list:
        for item in load_catalog()["datasets"]:
            print(f'{item["id"]}: {item["name"]} ({item["status"]})')
        return 0
    result=fetch_dataset(args.dataset,args.cache,max_bytes=args.max_bytes)
    print(json.dumps(result),flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DownloadError, OSError, ValueError) as error:
        raise SystemExit(f"Dataset download stopped: {error}")
