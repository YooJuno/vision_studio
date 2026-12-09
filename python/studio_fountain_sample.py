"""Prepare the official Open3D Fountain keyframes for Vision Studio mapping."""
from __future__ import annotations

import hashlib
import io
import re
import zipfile

import numpy as np


CAMERA = {
    "width": 640,
    "height": 480,
    "K": [[525.0, 0.0, 319.5], [0.0, 525.0, 239.5], [0.0, 0.0, 1.0]],
    "model": "pinhole",
    "rectified": True,
    "calibrated": True,
    "intrinsics_source": "Open3D Fountain demo PrimeSenseDefault nominal camera model",
}
DEPTH = {"registered_to": "rgb", "units_per_meter": 1000, "invalid_value": 0,
         "measurement": "optical_z", "registration_quality": "approximate source registration"}
CAPTURE_STAMP_SCALE_NS = 1000
MAX_SKEW_NS = 20_000_000


def _capture_members(archive, directory, extension):
    pattern = re.compile(rf"{directory}/([0-9]{{7}})-([0-9]{{12}})\.{extension}")
    members = []
    for info in archive.infolist():
        match = pattern.fullmatch(info.filename)
        if match:
            capture_index, stamp = map(int, match.groups())
            members.append((capture_index, stamp * CAPTURE_STAMP_SCALE_NS, info))
    return sorted(members, key=lambda entry: entry[:2])


def _pinned_archive(settings, path, budget):
    from fetch_examples import DownloadError, HTTPRange, MAX_MEMBER, write_file

    url = settings["archive_url"]
    size, digest = settings["archive_bytes"], settings["archive_sha256"]
    if type(size) is not int or not 0 < size <= MAX_MEMBER:
        raise DownloadError("Fountain ZIP exceeds the bounded standalone size")
    if path.is_file() and path.stat().st_size == size:
        packed = path.read_bytes()
        if hashlib.sha256(packed).hexdigest() == digest:
            return packed

    remote = HTTPRange(url, budget)
    if remote.size != size:
        raise DownloadError("Fountain ZIP size differs from the pinned release")
    packed = remote.at(0, size)
    if hashlib.sha256(packed).hexdigest() != digest:
        raise DownloadError("Fountain ZIP failed pinned SHA-256 verification")
    budget.checkpoint()
    write_file(path.parent, path.name, packed, replace=True)
    return packed


def fetch_fountain_rgbd(item, cache, budget):
    from fetch_examples import (DownloadError, MAX_MEMBER, decoded_image, json_file,
                                mark_incomplete, safe_path, verified_existing, write_file)

    root = safe_path(cache, item["id"])
    settings = item["source"]
    frame_count = settings["frame_count"]
    result = {"dataset": item["id"], "path": str(root), "frames": frame_count,
              "rgbd_pairs": frame_count, "synthetic_timing": False}
    if verified_existing(root, budget):
        return {**result, "cached": True}
    mark_incomplete(item, root)
    packed = _pinned_archive(settings, safe_path(cache, ".archives/SampleFountainRGBDImages.zip"), budget)
    budget.emit(phase="validating", files_done=0, files_total=frame_count,
                message="Checking the official Open3D Fountain RGB-D keyframes")

    frames, files = [], []
    height, width = CAMERA["height"], CAMERA["width"]
    last_indices = last_stamps = (-1, -1)
    observed_skew_ns = 0
    url = settings["archive_url"]
    try:
        with zipfile.ZipFile(io.BytesIO(packed)) as archive:
            colors = _capture_members(archive, "image", "jpg")
            depths = _capture_members(archive, "depth", "png")
            if len(colors) != frame_count or len(depths) != frame_count:
                raise DownloadError("Fountain ZIP lacks the expected RGB-D keyframes")
            for rgb, depth in zip(colors, depths):
                budget.checkpoint()
                rgb_index, rgb_time, rgb_info = rgb
                depth_index, depth_time, depth_info = depth
                skew_ns = abs(rgb_time - depth_time)
                if (rgb_index <= last_indices[0] or depth_index <= last_indices[1] or
                        rgb_time <= last_stamps[0] or depth_time <= last_stamps[1] or skew_ns > MAX_SKEW_NS):
                    raise DownloadError("Fountain RGB-D order or shared clock skew is invalid")
                last_indices, last_stamps = (rgb_index, depth_index), (rgb_time, depth_time)
                observed_skew_ns = max(observed_skew_ns, skew_ns)

                for info in (rgb_info, depth_info):
                    if not 0 < info.file_size <= MAX_MEMBER:
                        raise DownloadError("Fountain ZIP member exceeds the bounded size")
                    name = info.filename
                    files.append({**write_file(root, name, archive.read(info), archive_url=url,
                                               member=name, replace=True), "crc32": f"{info.CRC:08x}"})
                color_image = decoded_image(root / rgb_info.filename)
                depth_image = decoded_image(root / depth_info.filename)
                if (color_image.shape != (height, width, 3) or color_image.dtype != np.uint8 or
                        depth_image.shape != (height, width) or depth_image.dtype != np.uint16):
                    raise DownloadError("Fountain keyframes must match the supplied VGA RGB and uint16 depth projection")
                frames.append({"rgb": rgb_info.filename, "depth": depth_info.filename,
                               "timestamp_ns": rgb_time, "depth_timestamp_ns": depth_time,
                               "rgb_capture_index": rgb_index, "depth_capture_index": depth_index})
                budget.emit(files_done=len(frames), current_file=rgb_info.filename)
    except zipfile.BadZipFile as error:
        raise DownloadError("Fountain ZIP failed archive integrity validation") from error

    timing = {"clock_id": "fountain_shared_capture", "synthetic": False,
              "source": "Shared capture clock in original filenames. Microsecond scale follows the source capture cadence.",
              "max_rgb_depth_skew_ns": MAX_SKEW_NS, "observed_rgb_depth_skew_ns": observed_skew_ns}
    provenance = {"official_page": item["homepage"], "capture_reference": settings["capture_reference"],
                  "camera_reference": settings["camera_reference"],
                  "sequence": "Official sparse keyframes. Demo intrinsics and approximate registration.",
                  "reference_inputs": "Original reconstruction and pose log are excluded from mapping."}
    rgbd = {"schema_version": 1, "type": "rgbd", "camera": CAMERA, "depth": DEPTH, "consecutive_frames": False,
            "timing": timing, "world": {"frame_id": "camera0_flu", "gravity_aligned": False},
            "mapping_options": {"orb_features": 8000}, "provenance": provenance, "frames": frames}
    files.append(json_file(root, "rgbd.json", rgbd, replace=True))
    source = {"schema_version": 1, "complete": True, "dataset": item["name"],
              "dataset_format": "rgbd_manifest", "frame_count": frame_count,
              "license": item["license"], "source_conditions_reference": url,
              "timestamps_available": True, "synthetic_timing": False, "images_synthetic": False,
              "camera": CAMERA, "depth": DEPTH, "timing": timing,
              "sampling": {"archive_bytes": settings["archive_bytes"], "archive_sha256": settings["archive_sha256"],
                           "selected_rgbd_pairs": frame_count},
              "publication": "Local ignored cache. Sample redistribution rights are unconfirmed.",
              "files": files, **provenance}
    budget.checkpoint()
    json_file(root, "SOURCE.json", source, replace=True)
    return result
