"""Prepare a full registered Freiburg 3 RGB-D sequence without reading its archive into RAM."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import hashlib
import re
import struct
import tarfile


CHUNK_BYTES = 16 * 1024 * 1024
MAX_SKEW_NS = 20_000_000
CAMERA = {"width": 640, "height": 480,
          "K": [[535.4, 0., 320.1], [0., 539.2, 247.6], [0., 0., 1.]],
          "D": [0., 0., 0., 0., 0.], "model": "pinhole", "calibrated": True, "rectified": True}
DEPTH = {"registered_to": "rgb", "units_per_meter": 5000, "invalid_value": 0, "measurement": "optical_z"}
IMAGE_NAME = re.compile(r"(rgb|depth)/([0-9]{1,10}\.[0-9]{1,9})\.png")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR"
REFERENCE_FILES = {"rgb.txt", "depth.txt", "groundtruth.txt", "accelerometer.txt"}


def _archive(settings, path, budget):
    from fetch_examples import DownloadError, HTTPRange

    url, size = settings["archive_url"], settings["archive_bytes"]
    partial = path.with_suffix(path.suffix + ".part")
    pending = partial if not path.is_file() else path
    offset = pending.stat().st_size if pending.is_file() else 0
    if (pending == path and offset != size) or offset > size:
        pending.unlink()
        raise DownloadError("Cached TUM archive size differs from the pinned release. Retry to download a fresh copy.")
    if offset < size:
        remote = HTTPRange(url, budget)
        if remote.size != size or remote.etag != settings["archive_etag"]:
            raise DownloadError("TUM archive length or ETag differs from the pinned release")
        partial.parent.mkdir(parents=True, exist_ok=True)
        with partial.open("ab") as stream:
            while offset < size:
                budget.check(1)
                count = min(size - offset, CHUNK_BYTES, budget.remaining)
                budget.emit(current_file=path.name, message="Saving official TUM RGB-D archive")
                stream.write(remote.at(offset, count))
                stream.flush()
                offset += count

    budget.emit(phase="validating", current_file=path.name, message="Checking the TUM archive SHA-256")
    digest = hashlib.sha256()
    with pending.open("rb") as stream:
        while block := stream.read(CHUNK_BYTES):
            budget.checkpoint()
            digest.update(block)
    if digest.hexdigest() != settings["archive_sha256"]:
        pending.unlink(missing_ok=True)
        raise DownloadError("TUM archive failed pinned SHA-256 verification. Retry to download a fresh copy.")
    budget.checkpoint()
    if pending == partial:
        partial.replace(path)
    return path


def _rows(payload):
    for line in payload.decode("utf-8-sig").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            yield line.split()


def _image_index(payload, stream, filenames):
    from fetch_examples import timestamp_ns

    index = []
    for row in _rows(payload):
        if len(row) != 2:
            raise ValueError("TUM RGB and depth index rows require a timestamp and relative image filename")
        stamp, name = timestamp_ns(row[0]), row[1]
        match = IMAGE_NAME.fullmatch(name)
        if (name not in filenames or not match or match[1] != stream or timestamp_ns(match[2]) != stamp or
                (index and stamp <= index[-1][0])):
            raise ValueError("TUM RGB or depth index has an invalid original timestamp or missing image")
        index.append((stamp, name))
    return index


def _pair_images(rgb, depth):
    """Follow TUM's closest pairs first, consuming each source image at most once."""
    depth_times = [stamp for stamp, _ in depth]
    candidates = []
    for rgb_index, (stamp, _) in enumerate(rgb):
        lower = bisect_left(depth_times, stamp - MAX_SKEW_NS)
        upper = bisect_right(depth_times, stamp + MAX_SKEW_NS)
        candidates.extend((abs(stamp - depth_times[i]), rgb_index, i) for i in range(lower, upper))
    pairs, matched_rgb, matched_depth = [], set(), set()
    for _, rgb_index, depth_index in sorted(candidates):
        if rgb_index in matched_rgb or depth_index in matched_depth:
            continue
        matched_rgb.add(rgb_index)
        matched_depth.add(depth_index)
        pairs.append((rgb_index, depth_index))
    pairs.sort()
    frames = []
    for rgb_index, depth_index in pairs:
        stamp, name = rgb[rgb_index]
        depth_stamp, depth_name = depth[depth_index]
        if frames and depth_stamp <= frames[-1]["depth_timestamp_ns"]:
            raise ValueError("TUM clock associations cross in time")
        frames.append({"rgb": name, "depth": depth_name, "timestamp_ns": stamp, "depth_timestamp_ns": depth_stamp})
    return frames


def _extract(path, root, settings, budget):
    from fetch_examples import DownloadError, MAX_MEMBER, write_file

    prefix = settings["archive_root"] + "/"
    files, references = {}, {}
    budget.emit(phase="validating", current_file="", message="Extracting registered RGB and depth images")
    try:
        with tarfile.open(path, mode="r|gz") as archive:
            for member in archive:
                budget.checkpoint()
                if not member.name.startswith(prefix):
                    continue
                name = member.name[len(prefix):]
                image = IMAGE_NAME.fullmatch(name)
                if not image and name not in REFERENCE_FILES:
                    continue
                if not member.isfile() or not 0 < member.size <= MAX_MEMBER or name in files:
                    raise DownloadError("TUM archive contains an invalid or duplicate RGB-D member")
                with archive.extractfile(member) as stream:
                    payload = stream.read()
                if image:
                    depth = image[1] == "depth"
                    expected = (CAMERA["width"], CAMERA["height"], 16, 0) if depth else (CAMERA["width"], CAMERA["height"], 8, 2)
                    if not payload.startswith(PNG_SIGNATURE) or len(payload) < 33 or struct.unpack_from(">IIBB", payload, 16) != expected:
                        raise DownloadError("TUM RGB-D PNG dimensions or channels do not match the calibrated format")
                else:
                    references[name] = payload
                target = name if image else "source/" + name
                files[name] = write_file(root, target, payload, archive_url=settings["archive_url"],
                                         member=member.name, replace=True)
                if len(files) % 32 == 0:
                    budget.emit(files_done=len(files), current_file=target)
    except (tarfile.TarError, EOFError) as error:
        raise DownloadError("Invalid or truncated TUM tar archive") from error
    if not {"rgb.txt", "depth.txt"} <= references.keys():
        raise DownloadError("TUM archive lacks the official RGB and depth indexes")
    return files, references


def fetch_tum_rgbd(item, cache, budget):
    from fetch_examples import DownloadError, json_file, mark_incomplete, safe_path, verified_existing
    from studio_rgbd import RgbdSource

    root, settings = safe_path(cache, item["id"]), item["source"]
    if verified_existing(root, budget):
        return {"dataset": item["id"], "path": str(root), "cached": True}
    mark_incomplete(item, root)
    archive_path = safe_path(cache, ".archives/" + settings["archive_root"] + ".tgz")
    archive = _archive(settings, archive_path, budget)
    files, references = _extract(archive, root, settings, budget)
    rgb = _image_index(references["rgb.txt"], "rgb", files)
    depth = _image_index(references["depth.txt"], "depth", files)
    frames = _pair_images(rgb, depth)
    if len(frames) < 2 or len(frames) < .90 * max(len(rgb), len(depth)):
        raise DownloadError("TUM RGB-D association did not cover at least 90% of both source streams")
    stamps = [frame["timestamp_ns"] for frame in frames]
    span_ns = stamps[-1] - stamps[0]
    if span_ns < settings["minimum_span_ns"]:
        raise DownloadError("TUM RGB-D pairs do not cover the required capture duration")
    gap_ns = max(b - a for a, b in zip(stamps, stamps[1:]))
    if gap_ns > 1_000_000_000:
        raise DownloadError("TUM RGB-D sequence has a gap wider than one second")
    skew_ns = max(abs(frame["timestamp_ns"] - frame["depth_timestamp_ns"]) for frame in frames)
    timing = {"clock_id": "tum_original_unix", "source": "Original TUM rgb.txt and depth.txt timestamps",
              "synthetic": False, "max_rgb_depth_skew_ns": MAX_SKEW_NS, "observed_rgb_depth_skew_ns": skew_ns}
    provenance = {"official_page": item["homepage"], "camera_reference": settings["camera_reference"],
                  "sequence": settings["archive_root"], "capture_span_ns": span_ns,
                  "max_adjacent_rgb_gap_ns": gap_ns, "rgb_images": len(rgb), "depth_images": len(depth),
                  "paired_images": len(frames), "association": "Closest one-to-one pairs within 20 ms",
                  "reference_ground_truth": "source/groundtruth.txt" if "groundtruth.txt" in references else None,
                  "accelerometer_rows": sum(1 for _ in _rows(references.get("accelerometer.txt", b"")))}
    manifest = {"schema_version": 1, "type": "rgbd", "camera": CAMERA, "depth": DEPTH, "timing": timing,
                "world": {"frame_id": "camera0_flu", "gravity_aligned": False},
                "frames": frames, "provenance": provenance}
    metadata = json_file(root, "rgbd.json", manifest, replace=True)
    budget.checkpoint()
    source = RgbdSource(root)
    source.read(0)
    source.read(source.count - 1)
    sampling = {key: settings[key] for key in ("archive_url", "archive_bytes", "archive_etag", "archive_sha256")}
    complete = {"schema_version": 1, "complete": True, "dataset": item["name"], "dataset_format": "rgbd_manifest",
                "frame_count": len(frames), "license": item["license"], "license_url": item["license_url"],
                "camera": CAMERA, "depth": DEPTH, "timing": timing, "sampling": sampling,
                "sensor_streams_used_for_mapping": ["rgb", "registered_depth"],
                "files": [*files.values(), metadata], **provenance}
    budget.checkpoint()
    json_file(root, "SOURCE.json", complete, replace=True)
    return {"dataset": item["id"], "path": str(root), "frames": len(frames), "duration_ns": span_ns}
