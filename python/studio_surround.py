"""Calibrated four-camera, flat-ground AVM. Geometry and pixels stay outside GL.

The optional example's camera/layout convention follows Zhao Liang's MIT
surround-view-system-introduction; see THIRD_PARTY_NOTICES.md. No upstream
Python is imported or executed. Homographies describe a ground plane, not depth.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import yaml

CAMERAS = ("front", "back", "left", "right")
MODES = ("avm_feather", "avm_feather_gain", "avm_hard", "avm_coverage", "avm_undistorted")
MAX_PIXELS = 2_500_000


def local_file(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("AVM paths must be relative to the dataset")
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f"Missing or escaping AVM file: {name}")
    return path


def integer(value, label, low=0, high=2**63-1):
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ValueError(f"{label} must be an integer in {low}..{high}")
    return value


def matrix(value, shape, label):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f"AVM {label} must be a finite {shape} matrix")
    return result


def calibration_data(root, value):
    if isinstance(value, dict):
        return value
    path = local_file(root, value)
    if path.suffix.lower()==".json":
        return json.loads(path.read_text(encoding="utf-8"))
    # Read UTF-8 ourselves for Windows paths. A restricted YAML constructor
    # also avoids FileStorage integer overflow for integral-looking doubles.
    class CalibrationLoader(yaml.SafeLoader):
        pass
    def opencv_matrix(loader,node):
        value=loader.construct_mapping(node,deep=True)
        rows=integer(value["rows"],"Calibration matrix rows",0,64)
        cols=integer(value["cols"],"Calibration matrix columns",0,64)
        if rows*cols!=len(value["data"]) or value["dt"] not in {"d","f","i"}:
            raise ValueError("Invalid OpenCV calibration matrix")
        return np.asarray(value["data"],dtype=int if value["dt"]=="i" else float).reshape(rows,cols).tolist()
    CalibrationLoader.add_constructor("tag:yaml.org,2002:opencv-matrix",opencv_matrix)
    text=path.read_text(encoding="utf-8")
    if text.startswith("%YAML:"):
        text=text.partition("\n")[2]
    result=yaml.load(text,Loader=CalibrationLoader)
    if not isinstance(result,dict):
        raise ValueError("AVM calibration must contain a mapping")
    return result


class GroundCamera:
    def __init__(self, root, entry, canvas, vehicle):
        self.name = entry["id"]
        data = calibration_data(root, entry["calibration"])
        self.model = entry.get("model", "opencv_fisheye")
        if self.model not in {"opencv_fisheye", "pinhole"}:
            raise ValueError("AVM camera model must be opencv_fisheye or pinhole")
        self.k = matrix(data["camera_matrix"], (3, 3), "camera_matrix")
        if min(self.k[0, 0], self.k[1, 1]) <= 0 or not np.allclose(self.k[2], [0, 0, 1]) or abs(self.k[0, 1])+abs(self.k[1, 0]) > 1e-10:
            raise ValueError("AVM intrinsics must have positive focal lengths and zero skew")
        self.d = np.asarray(data.get("dist_coeffs", []), float).reshape(-1)
        if not np.isfinite(self.d).all() or (self.model == "opencv_fisheye" and self.d.size != 4):
            raise ValueError("OpenCV fisheye requires four finite distortion coefficients")
        if self.model == "pinhole" and self.d.size not in {0, 4, 5, 8, 12, 14}:
            raise ValueError("Unsupported AVM pinhole distortion")
        resolution = np.asarray(data["resolution"]).reshape(-1).tolist()
        if len(resolution) != 2:
            raise ValueError("AVM resolution needs width and height")
        self.size = tuple(integer(v, "Camera resolution", 1, 8192) for v in resolution)
        if self.size[0] * self.size[1] > 16_000_000:
            raise ValueError("AVM input exceeds the pixel limit")
        self.new_k = self.k.copy()
        scale = np.asarray(data.get("scale_xy", [1., 1.]), float).reshape(-1)
        shift = np.asarray(data.get("shift_xy", [0., 0.]), float).reshape(-1)
        if scale.shape != (2,) or shift.shape != (2,) or not np.isfinite([scale, shift]).all() or min(scale) <= 0:
            raise ValueError("AVM scale/shift need finite pairs and positive scales")
        self.new_k[0, 0] *= scale[0]
        self.new_k[1, 1] *= scale[1]
        self.new_k[:2, 2] += shift
        h = matrix(data["project_matrix"], (3, 3), "project_matrix")
        self.project_matrix = h.copy()
        magnitude = np.max(np.abs(h))
        if magnitude > 0:
            h = h / magnitude
        if np.linalg.matrix_rank(h) < 3:
            raise ValueError("AVM projection homography is singular")
        roi = entry["roi"]
        if not isinstance(roi, list) or len(roi) != 4:
            raise ValueError("AVM ROI needs x,y,width,height")
        self.x, self.y, self.w, self.h = [integer(v, "ROI", 0, 8192) for v in roi]
        if not self.w or not self.h or self.x + self.w > canvas[0] or self.y + self.h > canvas[1]:
            raise ValueError("AVM ROI is outside the canvas")
        rotation = entry.get("rotation_deg", 0)
        if rotation not in {0, 90, 180, 270} or isinstance(rotation, bool):
            raise ValueError("AVM rotation must be 0,90,180,270 clockwise degrees")
        self.rotation_deg = rotation
        pw, ph = (self.h, self.w) if rotation in {90, 270} else (self.w, self.h)
        rotate = {0: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                  90: [[0, -1, ph-1], [1, 0, 0], [0, 0, 1]],
                  180: [[-1, 0, pw-1], [0, -1, ph-1], [0, 0, 1]],
                  270: [[0, 1, 0], [-1, 0, pw-1], [0, 0, 1]]}[rotation]
        self.homography = np.asarray(rotate, float) @ h
        yy, xx = np.indices((self.h, self.w), dtype=np.float64)
        points = np.stack((xx, yy, np.ones_like(xx)), -1).reshape(-1, 3) @ np.linalg.inv(self.homography).T
        denominator = points[:, 2:3]
        finite = np.abs(denominator[:, 0]) > 1e-10
        rectified = points[:, :2] / np.where(np.abs(denominator) > 1e-10, denominator, 1)
        normalized = np.c_[rectified, np.ones(len(rectified))] @ np.linalg.inv(self.new_k).T
        if self.model == "opencv_fisheye":
            # OpenCV's fisheye kernel expects packed two-channel points. The
            # sliced Nx3 array has a different row stride; always pack it.
            packed = np.ascontiguousarray(normalized[:, :2]).reshape(-1, 1, 2)
            raw = cv2.fisheye.distortPoints(packed, self.k, self.d)
        else:
            raw, _ = cv2.projectPoints(normalized, np.zeros(3), np.zeros(3), self.k, self.d)
        raw = np.asarray(raw).reshape(-1, 2)
        valid = finite & np.isfinite(raw).all(1) & (raw[:, 0] >= 0) & (raw[:, 0] < self.size[0]-1) & (raw[:, 1] >= 0) & (raw[:, 1] < self.size[1]-1)
        valid &= (rectified[:, 0] >= 0) & (rectified[:, 0] < self.size[0]-1) & (rectified[:, 1] >= 0) & (rectified[:, 1] < self.size[1]-1)
        self.valid = valid.reshape(self.h, self.w).astype(np.uint8)
        x0, y0, x1, y1 = vehicle
        self.valid[max(0, y0-self.y):max(0, min(self.h, y1-self.y)),
                   max(0, x0-self.x):max(0, min(self.w, x1-self.x))] = 0
        raw[~valid] = -1
        self.map_x = raw[:, 0].reshape(self.h, self.w).astype(np.float32)
        self.map_y = raw[:, 1].reshape(self.h, self.w).astype(np.float32)
        # A padded zero border gives finite distances even for an all-valid ROI.
        self.weight = cv2.distanceTransform(np.pad(self.valid, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]

    @property
    def slices(self):
        return np.s_[self.y:self.y+self.h, self.x:self.x+self.w]

    def warp(self, image):
        if image is None or image.dtype != np.uint8 or image.shape != (self.size[1], self.size[0], 3):
            raise ValueError(f"{self.name}: input resolution must match its original calibration {self.size}")
        return cv2.remap(image, self.map_x, self.map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def undistort(self, image):
        if self.model == "opencv_fisheye":
            maps = cv2.fisheye.initUndistortRectifyMap(self.k, self.d, np.eye(3), self.new_k, self.size, cv2.CV_32FC1)
        else:
            maps = cv2.initUndistortRectifyMap(self.k, self.d, np.eye(3), self.new_k, self.size, cv2.CV_32FC1)
        return cv2.remap(image, *maps, cv2.INTER_LINEAR)


class SurroundSource:
    synthetic = False
    k = None
    vo_supported = False
    vo_unavailable_reason = "AVM is a multi-camera ground-plane projection, not a pinhole VO image"
    camera_view = "four-camera AVM"
    dataset_format = "surround_avm"

    def __init__(self, path):
        started = time.perf_counter()
        path = Path(path).expanduser().resolve()
        self.root = path if path.is_dir() else path.parent
        self.input_path = str(path)
        data = json.loads((self.root / "surround.json").read_text(encoding="utf-8"))
        if data.get("schema_version") != 1 or data.get("kind") != "surround_avm":
            raise ValueError("Unsupported AVM manifest")
        self.name = data.get("name", "Calibrated four-camera AVM")
        canvas = data["canvas"]
        self.canvas = tuple(integer(canvas[key], "AVM canvas", 1, 4096) for key in ("width", "height"))
        if self.canvas[0]*self.canvas[1] > MAX_PIXELS or canvas.get("units") != "pixels":
            raise ValueError("AVM canvas must use pixels and stay within the pixel limit")
        self.vehicle = [integer(v, "Vehicle rectangle", 0, 4096) for v in canvas["vehicle_rect"]]
        if len(self.vehicle) != 4 or not (0 <= self.vehicle[0] < self.vehicle[2] <= self.canvas[0] and 0 <= self.vehicle[1] < self.vehicle[3] <= self.canvas[1]):
            raise ValueError("Vehicle rectangle is outside the AVM canvas")
        entries = data["cameras"]
        if not isinstance(entries, list) or len(entries) != 4 or {item["id"] for item in entries} != set(CAMERAS):
            raise ValueError("AVM needs exactly front,back,left,right camera calibrations")
        self.cameras = {name: GroundCamera(self.root, next(item for item in entries if item["id"] == name), self.canvas, self.vehicle) for name in CAMERAS}
        frames = data["frames"]
        if not isinstance(frames, list) or not 1 <= len(frames) <= 100_000:
            raise ValueError("AVM manifest needs bounded frame groups")
        self.groups = []
        previous = {}
        self.timestamps_recorded = all(isinstance(frame.get("timestamps_ns"), dict) for frame in frames)
        if not self.timestamps_recorded and (len(frames) != 1 or "timestamps_ns" in frames[0]):
            raise ValueError("AVM sequences require timestamps for every camera; only one unrecorded example group is allowed")
        self.clock_domain = data.get("clock_domain")
        if self.timestamps_recorded and (not isinstance(self.clock_domain, str) or not self.clock_domain.strip()):
            raise ValueError("Recorded AVM groups require an explicit shared clock_domain")
        self.max_skew_ns = integer(data.get("max_skew_ns", 5_000_000), "AVM maximum skew", 0, 1_000_000_000)
        for frame in frames:
            if set(frame["images"]) != set(CAMERAS):
                raise ValueError("Every AVM group needs all four camera images")
            paths = {name: local_file(self.root, frame["images"][name]) for name in CAMERAS}
            stamps = frame.get("timestamps_ns")
            if self.timestamps_recorded:
                if set(stamps) != set(CAMERAS):
                    raise ValueError("Every AVM group needs all four timestamps")
                stamps = {name: integer(stamps[name], "Camera timestamp_ns") for name in CAMERAS}
                if max(stamps.values())-min(stamps.values()) > self.max_skew_ns:
                    raise ValueError("AVM camera group exceeds max_skew_ns")
                if any(stamps[name] <= previous[name] for name in previous):
                    raise ValueError("Each AVM camera clock must strictly increase")
                previous = stamps
            self.groups.append((paths, stamps))
        self.count = len(frames)
        self.independent_images = self.count == 1
        self.fps = float(1e9 / np.median(np.diff([group[1]["front"] for group in self.groups]))) if self.count > 1 else 0.
        self.width, self.height = self.canvas
        self.calibration_source = "Per-camera original intrinsics/distortion and supplied ground homographies"
        self.timing_source = "Recorded per-camera timestamps; explicit grouped replay" if self.timestamps_recorded else "Unrecorded four-camera example group; synchronization is not verified"
        self.cached_index = None
        self.raw = self.warped = self.cached_render = None
        self.coverage = np.zeros((self.canvas[1], self.canvas[0]), np.uint8)
        for camera in self.cameras.values():
            self.coverage[camera.slices] += camera.valid
        total = np.zeros(self.coverage.shape, np.float32)
        best = np.zeros_like(total)
        owner = np.full(self.coverage.shape, 255, np.uint8)
        for i, camera in enumerate(self.cameras.values()):
            region = camera.slices
            total[region] += camera.weight
            keep = camera.weight > best[region]
            owner[region][keep] = i
            np.maximum(best[region], camera.weight, out=best[region])
        for i, camera in enumerate(self.cameras.values()):
            camera.normalized_weight = np.zeros_like(camera.weight)
            np.divide(camera.weight, total[camera.slices], out=camera.normalized_weight, where=total[camera.slices] > 0)
            camera.hard_mask = ((owner[camera.slices] == i) & (camera.valid > 0)).astype(np.uint8)
        palette = np.array([[20,20,25],[85,160,60],[220,160,45],[150,80,220],[220,80,180]], np.uint8)
        self.coverage_image = palette[self.coverage]
        self.covered_pixels = int(np.count_nonzero(self.coverage))
        self.overlap_pixels = int(np.count_nonzero(self.coverage > 1))
        self.setup_ms = (time.perf_counter()-started)*1000

    def time(self, index):
        return (self.groups[index][1]["front"]-self.groups[0][1]["front"])/1e9 if self.timestamps_recorded else 0.

    def timestamp_ns(self, index):
        return self.groups[index][1]["front"] if self.timestamps_recorded else 0

    def set_calibration(self, path):
        raise ValueError("AVM calibration belongs to four cameras; edit surround.json and reopen the group")

    def close(self):
        self.raw = self.warped = self.cached_render = None
        self.cached_index = None
        self.cameras.clear()

    def frame_calibration(self):
        return {"original_camera_model": "four calibrated cameras", "processed_camera_model": "ground_plane_canvas",
                "K": None, "units": "pixels", "metric_scale_available": False,
                "cameras": {name: {"model": camera.model, "K": camera.k.tolist(), "D": camera.d.tolist(),
                    "rectified_K": camera.new_k.tolist(), "resolution": list(camera.size),
                    "project_matrix": camera.project_matrix.tolist(), "rotation_deg": camera.rotation_deg,
                    "homography": camera.homography.tolist(), "roi": [camera.x, camera.y, camera.w, camera.h]}
                    for name, camera in self.cameras.items()}}

    def dataset_metadata(self):
        return {"units": "pixels", "box_units": None, "camera_frame": "avm_canvas", "intrinsics_calibrated": False,
                "geometry_source": "calibrated_ground_plane_projection", "camera_count": 4,
                "surround": {"cameras": list(CAMERAS), "canvas_size": list(self.canvas), "canvas_units": "pixels",
                    "vehicle_rect": self.vehicle,
                    "ground_plane_assumption": True, "metric_scale_available": False,
                    "synchronization_verified": self.timestamps_recorded, "clock_domain": self.clock_domain,
                    "max_skew_ns": self.max_skew_ns, "modes": list(MODES), "map_setup_ms": self.setup_ms},
                "streams": {name: {"available": True, "count": self.count, "model": cam.model,
                    "resolution": list(cam.size), "intrinsics_calibrated": True} for name, cam in self.cameras.items()}}

    def _prepare(self, index):
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < self.count:
            raise ValueError("AVM frame outside source")
        hit = self.cached_index == index
        stages = {"decode": 0., "avm_remap": 0.}
        if not hit:
            started = time.perf_counter()
            raw = {}
            for name, path in self.groups[index][0].items():
                raw[name] = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            stages["decode"] = (time.perf_counter()-started)*1000
            started = time.perf_counter()
            warped = {name: cam.warp(raw[name]) for name, cam in self.cameras.items()}
            stages["avm_remap"] = (time.perf_counter()-started)*1000
            self.raw, self.warped = raw, warped
            self.cached_index, self.cached_render = index, None
        return hit, stages

    def _gains(self):
        equations, targets = [], []
        cameras = list(self.cameras.values())
        for i, a in enumerate(cameras):
            for j, b in enumerate(cameras[:i]):
                x, y = max(a.x, b.x), max(a.y, b.y)
                right, bottom = min(a.x+a.w, b.x+b.w), min(a.y+a.h, b.y+b.h)
                if right <= x or bottom <= y:
                    continue
                sa, sb = np.s_[y-a.y:bottom-a.y:4, x-a.x:right-a.x:4], np.s_[y-b.y:bottom-b.y:4, x-b.x:right-b.x:4]
                ga = cv2.cvtColor(self.warped[a.name][sa], cv2.COLOR_BGR2GRAY)
                gb = cv2.cvtColor(self.warped[b.name][sb], cv2.COLOR_BGR2GRAY)
                mask = (a.valid[sa] > 0) & (b.valid[sb] > 0) & (ga > 16) & (gb > 16) & (ga < 240) & (gb < 240)
                if np.count_nonzero(mask) < 64:
                    continue
                row = np.zeros(4); row[i], row[j] = 1, -1
                equations.append(row)
                targets.append(float(np.median(np.log(gb[mask].astype(float)/ga[mask]))))
        if not equations:
            return np.ones(4)
        equations.append(np.array([1., 0, 0, 0])); targets.append(0.)
        gains = np.exp(np.linalg.lstsq(equations, targets, rcond=None)[0])
        return np.clip(gains, .7, 1.4)

    def stitch(self, mode="avm_feather"):
        height, width = self.canvas[1], self.canvas[0]
        if mode == "avm_coverage":
            return self.coverage_image.copy(), [1.,1.,1.,1.]
        gains = self._gains() if mode == "avm_feather_gain" else np.ones(4)
        output = np.zeros((height, width, 3), np.uint8 if mode == "avm_hard" else np.float32)
        for i, cam in enumerate(self.cameras.values()):
            region = cam.slices
            if mode == "avm_hard":
                cv2.copyTo(self.warped[cam.name], cam.hard_mask, output[region])
            else:
                contribution = np.multiply(self.warped[cam.name], cam.normalized_weight[..., None], dtype=np.float32)
                if gains[i] != 1.:
                    contribution *= gains[i]
                output[region] += contribution
        if mode != "avm_hard":
            # Contributions are nonnegative. OpenCV rounds and saturates in a
            # single pass, avoiding full-canvas divide/clip/astype temporaries.
            output = cv2.convertScaleAbs(output)
        return output, gains.tolist()

    def frame(self, index):
        self._prepare(index)
        return self.stitch()[0], []

    def cache_bytes(self):
        arrays = [self.coverage, self.coverage_image]
        for camera in self.cameras.values():
            arrays.extend((camera.map_x, camera.map_y, camera.valid, camera.weight, camera.normalized_weight, camera.hard_mask))
        for group in (self.raw, self.warped):
            if group is not None:
                arrays.extend(group.values())
        if self.cached_render is not None:
            arrays.append(self.cached_render[1])
        return sum(array.nbytes for array in arrays)

    def surround_frame(self, index, mode="avm_feather"):
        if mode not in MODES:
            raise ValueError("Unknown AVM algorithm/view")
        hit, stages = self._prepare(index)
        render_hit = self.cached_render is not None and self.cached_render[0] == mode
        started = time.perf_counter()
        if render_hit:
            image, gains = self.cached_render[1:]
        else:
            bird, gains = self.stitch(mode)
            # The rectangle is a display marker for unobserved vehicle space.
            x0, y0, x1, y1 = self.vehicle
            cv2.rectangle(bird, (x0, y0), (x1-1, y1-1), (48, 54, 64), -1)
            cv2.rectangle(bird, (x0, y0), (x1-1, y1-1), (150, 165, 180), 2)
            cv2.putText(bird, "EGO", (x0+20, (y0+y1)//2), cv2.FONT_HERSHEY_SIMPLEX, .8, (220, 230, 240), 2)
            image = np.full((850, 1640, 3), (26, 22, 18), np.uint8)
            cv2.putText(image, "4 CAMERA INPUTS" if mode != "avm_undistorted" else "RECTIFIED CAMERA INPUTS", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, .7, (220, 230, 240), 1, cv2.LINE_AA)
            for i, name in enumerate(CAMERAS):
                original = self.cameras[name].undistort(self.raw[name]) if mode == "avm_undistorted" else self.raw[name]
                thumb = cv2.resize(original, (480, 320), interpolation=cv2.INTER_AREA)
                x, y = 20+(i % 2)*490, 65+(i//2)*355
                cv2.putText(image, name.upper(), (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, .6, (100, 210, 235), 1, cv2.LINE_AA)
                image[y:y+320, x:x+480] = thumb
            cv2.putText(image, "GROUND-PLANE AVM / "+mode.removeprefix("avm_"), (1015, 32), cv2.FONT_HERSHEY_SIMPLEX, .6, (220, 230, 240), 1, cv2.LINE_AA)
            bh = 760; bw = round(bird.shape[1]*bh/bird.shape[0])
            bird = cv2.resize(bird, (bw, bh), interpolation=cv2.INTER_AREA)
            if bw > 610:
                bird = cv2.resize(bird, (610, round(610*bird.shape[0]/bird.shape[1])), interpolation=cv2.INTER_AREA)
            image[60:60+bird.shape[0], 1015:1015+bird.shape[1]] = bird
            note = "UNRECORDED EXAMPLE GROUP - synchronization not verified" if not self.timestamps_recorded else "RECORDED GROUP - per-camera timestamps and skew preserved"
            cv2.putText(image, note, (20, 820), cv2.FONT_HERSHEY_SIMPLEX, .52, (120, 185, 235), 1, cv2.LINE_AA)
            self.cached_render = mode, image, gains
        stages["avm_blend_layout"] = (time.perf_counter()-started)*1000
        stamps = self.groups[index][1]
        details = {"algorithm": mode, "camera_count": 4, "ground_plane_assumption": True,
                   "canvas_units": "pixels", "metric_scale_available": False,
                   "synchronization_verified": self.timestamps_recorded,
                   "timestamps_ns": stamps, "clock_domain": self.clock_domain,
                   "skew_ns": max(stamps.values())-min(stamps.values()) if stamps else None,
                   "max_skew_ns": self.max_skew_ns, "map_cache_hit": True,
                   "frame_cache_hit": hit, "render_cache_hit": render_hit, "exposure_gains": dict(zip(CAMERAS, gains)),
                   "covered_pixels": self.covered_pixels, "overlap_pixels": self.overlap_pixels,
                   "canvas_pixels": int(self.coverage.size), "vehicle_region_is_observed": False,
                   "kind": "calibrated_ground_plane_projection", "stages_ms": stages}
        return image, details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--mode", choices=MODES, default="avm_feather")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = SurroundSource(args.input)
    image, info = source.surround_frame(args.frame, args.mode)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(args.output.suffix, image)
    if not ok:
        raise ValueError("Cannot encode AVM image")
    args.output.write_bytes(encoded.tobytes())
    args.output.with_suffix(".json").write_text(json.dumps(info, indent=2)+"\n")
    print(json.dumps(info))


if __name__ == "__main__":
    main()
