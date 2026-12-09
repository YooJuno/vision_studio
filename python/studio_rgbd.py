"""Calibrated registered RGB-D ORB/PnP odometry and bounded metric point mapping.

This CPU baseline has no loop closure, bundle adjustment, automatic
relocalization, IMU fusion or robot connection. Saved ORB landmark maps support
an explicit, separate global PnP localization query.
"""
from __future__ import annotations
from collections import OrderedDict, deque
import json
from pathlib import Path
import time

import cv2
import numpy as np

from studio_core import C, quaternion
from studio_mapping import VoxelCloud, build_occupancy, export_nav2, write_ply

OPTICAL_TO_FLU = np.eye(4)
OPTICAL_TO_FLU[:3, :3] = C


def _ns(value):
    if not isinstance(value, int) or isinstance(value, bool) or not -(2**63) <= value < 2**63:
        raise ValueError("RGB-D timestamps must be exact signed 64-bit integer nanoseconds")
    return value


def _transform(value):
    matrix = np.asarray(value, float)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-8) or \
            not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-6):
        raise ValueError("Pose must be a finite rigid T_parent_child transform, not a scale/shear")
    return matrix


def _intrinsics(camera):
    if camera.get("model") != "pinhole" or camera.get("calibrated") is not True or camera.get("rectified") is not True:
        raise ValueError("RGB-D requires explicitly calibrated, rectified pinhole RGB and registered depth")
    width, height = camera.get("width"), camera.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or min(width, height) <= 0:
        raise ValueError("Calibrated camera width/height must be positive integers")
    k = np.asarray(camera.get("K"), float)
    if k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0 or \
            not np.allclose(k[2], [0, 0, 1]) or abs(k[0, 1]) > 1e-10 or abs(k[1, 0]) > 1e-10 or np.any(np.asarray(camera.get("D", [0]), float) != 0):
        raise ValueError("RGB-D needs finite zero-skew rectified K and no unhandled distortion")
    return k


def _member(root, text):
    if not isinstance(text, str) or not text:
        raise ValueError("RGB-D frame paths must be nonempty relative paths")
    relative = Path(text)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("RGB-D frame paths must stay inside their manifest directory")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Missing or escaping RGB-D frame: " + text)
    return path


class RgbdSource:
    def __init__(self, path):
        path = Path(path).expanduser().resolve()
        self.input_path = path
        self.path = path / "rgbd.json" if path.is_dir() else path
        self.root = self.path.parent
        self.manifest = json.loads(self.path.read_text(encoding="utf-8"))
        m = self.manifest
        if m.get("schema_version") != 1 or m.get("type") != "rgbd":
            raise ValueError("Expected schema_version 1 type rgbd manifest")
        self.mapping_options = m.get("mapping_options", {})
        if not isinstance(self.mapping_options, dict) or self.mapping_options.keys() - {"orb_features"}:
            raise ValueError("RGB-D manifest mapping_options supports only orb_features")
        if m.get("units", "meters") != "meters":
            raise ValueError("RGB-D mapping cannot use arbitrary-scale or nonmetric geometry")
        self.camera = m.get("camera", {})
        self.k = _intrinsics(self.camera)
        self.width, self.height = self.camera["width"], self.camera["height"]
        self.depth = m.get("depth", {})
        self.scale = self.depth.get("units_per_meter", 0)
        if self.depth.get("registered_to") != "rgb" or self.depth.get("measurement") != "optical_z" or isinstance(self.scale, bool) or \
                not isinstance(self.scale, (int, float)) or not np.isfinite(self.scale) or self.scale <= 0 or \
                self.depth.get("invalid_value") != 0:
            raise ValueError("Depth must be RGB-registered optical Z, explicit positive units_per_meter, invalid value 0")
        self.timing = m.get("timing", {})
        # Older Fountain samples predate the explicit flag and have a fixed manifest clock ID.
        self.consecutive_frames = m.get("consecutive_frames", self.timing.get("clock_id") != "fountain_shared_capture")
        if type(self.consecutive_frames) is not bool:
            raise ValueError("consecutive_frames must be true or false")
        skew = self.timing.get("max_rgb_depth_skew_ns")
        if not self.timing.get("clock_id") or not self.timing.get("source") or not isinstance(self.timing.get("synthetic"), bool) or \
                not isinstance(skew, int) or isinstance(skew, bool) or not 0 <= skew <= 50000000:
            raise ValueError("Declare shared clock/source, synthetic timing flag and RGB/depth skew budget <=50ms")
        self.world = m.get("world", {"frame_id": "camera0_flu", "gravity_aligned": False})
        if self.world.get("units", "meters") != "meters":
            raise ValueError("World alignment translations must use metric meters")
        if not isinstance(self.world.get("frame_id"), str) or not self.world["frame_id"] or \
                not isinstance(self.world.get("gravity_aligned"), bool):
            raise ValueError("Declare the world frame and whether gravity alignment is provided")
        if self.world["gravity_aligned"] and not self.world.get("alignment_source"):
            raise ValueError("Gravity alignment needs explicit calibration/assumption provenance")
        self.initial_flu = _transform(self.world.get("T_world_camera0_flu", np.eye(4)))
        self.frames = m.get("frames", [])
        if not isinstance(self.frames, list) or not self.frames or len(self.frames) > 100000:
            raise ValueError("RGB-D requires a bounded, nonempty ordered frame list")
        self.paths = []
        previous_rgb = previous_depth = None
        for frame in self.frames:
            rgb_stamp, depth_stamp = _ns(frame.get("timestamp_ns")), _ns(frame.get("depth_timestamp_ns"))
            if previous_rgb is not None and (rgb_stamp <= previous_rgb or depth_stamp <= previous_depth):
                raise ValueError("RGB and depth timestamps must both strictly increase; no reordered/missing pairs")
            if abs(rgb_stamp - depth_stamp) > skew:
                raise ValueError("RGB/depth timestamps exceed the declared shared-clock skew budget")
            self.paths.append((_member(self.root, frame.get("rgb")), _member(self.root, frame.get("depth"))))
            previous_rgb, previous_depth = rgb_stamp, depth_stamp
        self.count = len(self.frames)

    def read(self, index):
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < self.count:
            raise ValueError("RGB-D frame index is outside source")
        rgb, depth = self.paths[index]
        # imdecode preserves Unicode filesystem support on all three platforms.
        image = cv2.imdecode(np.frombuffer(rgb.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        raw = cv2.imdecode(np.frombuffer(depth.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape != (self.height, self.width, 3) or raw is None or \
                raw.shape != (self.height, self.width) or raw.dtype not in (np.uint16, np.float32, np.float64):
            raise ValueError("RGB/depth dimensions and calibrated registration must match exactly; depth needs uint16/float")
        depth_m = raw.astype(np.float32) / self.scale
        depth_m[(raw == 0) | ~np.isfinite(depth_m) | (depth_m <= 0)] = 0
        frame = self.frames[index]
        return image, depth_m, frame["timestamp_ns"], frame["depth_timestamp_ns"]

    def info(self):
        return {"manifest": str(self.path), "count": self.count, "camera": self.camera, "depth": self.depth,
                "timing": self.timing, "world": self.world, "units": "meters", "ordered_frames": True,
                "timestamp_note": "Synthetic order only; not sensor capture time or a live odometry clock" if self.timing["synthetic"]
                                  else "Original integer ns in declared shared RGB/depth clock",
                "provenance": self.manifest.get("provenance", {})}


def write_rgbd_manifest(directory, frames, *, camera, depth, timing, world=None):
    """Write explicit file-pair records; this never invents capture timestamps."""
    path = Path(directory) / "rgbd.json"
    value = {"schema_version": 1, "type": "rgbd", "camera": camera, "depth": depth,
             "timing": timing, "world": world or {"frame_id": "camera0_flu", "gravity_aligned": False}, "frames": frames}
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    RgbdSource(path)  # Validate the same contract as normal imports.
    return str(path)


def backproject(pixels, depths, k):
    uv, z = np.asarray(pixels, float).reshape(-1, 2), np.asarray(depths, float).reshape(-1)
    if len(uv) != len(z) or not np.isfinite(uv).all() or not np.isfinite(z).all() or np.any(z <= 0):
        raise ValueError("Backprojection needs finite pixels and strictly positive metric optical Z")
    return np.column_stack([(uv[:, 0] - k[0, 2]) * z / k[0, 0],
                            (uv[:, 1] - k[1, 2]) * z / k[1, 1], z])


def estimate_pnp(points, pixels, k, *, min_inliers=15, reprojection_px=3.):
    """Estimate T_camera_object using actual robust calibrated PnP."""
    points, pixels = np.asarray(points, float).reshape(-1, 3), np.asarray(pixels, float).reshape(-1, 2)
    if not isinstance(min_inliers, int) or isinstance(min_inliers, bool) or min_inliers < 6 or \
            not np.isfinite(reprojection_px) or reprojection_px <= 0:
        raise ValueError("PnP needs at least six inliers and a positive reprojection threshold")
    failed = {"success": False, "status": "insufficient_correspondences", "inliers": 0, "indices": []}
    if len(points) != len(pixels) or not np.isfinite(points).all() or not np.isfinite(pixels).all():
        raise ValueError("PnP needs matching finite 3D/2D correspondences")
    if len(points) < max(6, min_inliers): return failed
    if np.linalg.svd(points - points.mean(0), compute_uv=False)[1] < 1e-5 or \
            np.linalg.eigvalsh(np.cov(pixels.T))[0] < 4.:
        return {**failed, "status": "degenerate_geometry"}
    try:
        ok, rv, tv, inliers = cv2.solvePnPRansac(points, pixels, k, None, iterationsCount=200,
                reprojectionError=float(reprojection_px), confidence=.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inliers is None or len(inliers) < min_inliers:
            return {**failed, "status": "pnp_rejected"}
        indices = inliers[:, 0]
        rv, tv = cv2.solvePnPRefineLM(points[indices], pixels[indices], k, None, rv, tv)
        projected = cv2.projectPoints(points[indices], rv, tv, k, None)[0][:, 0]
        errors = np.linalg.norm(projected - pixels[indices], axis=1)
        keep = np.isfinite(errors) & (errors <= reprojection_px)
        indices, errors = indices[keep], errors[keep]
        rotation = cv2.Rodrigues(rv)[0]
        transform = np.eye(4); transform[:3, :3] = rotation; transform[:3, 3] = tv[:, 0]
        if len(indices) < min_inliers or np.any((points[indices] @ rotation.T + tv[:, 0])[:, 2] <= 0):
            return {**failed, "status": "pnp_rejected"}
        transform = _transform(transform)
    except cv2.error:
        return {**failed, "status": "pnp_rejected"}
    return {"success": True, "status": "tracked", "inliers": len(indices), "indices": indices.astype(int).tolist(),
            "reprojection_rmse_px": float(np.sqrt(np.mean(errors**2))), "transform": transform.tolist()}


def _matches(first, second, ratio=.75):
    if first is None or second is None or min(len(first), len(second)) < 2:
        return []
    candidates = [pair[0] for pair in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(first, second, k=2)
                  if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
    unique = {}
    for match in sorted(candidates, key=lambda m: m.distance):
        unique.setdefault(match.trainIdx, match)
    return list(unique.values())


MAX_MAPPING_FRAMES = 10000

DEFAULT_OPTIONS = {"first_frame": 0, "max_frames": 100, "max_points": 20000, "voxel_size_m": .05, "depth_stride": 4,
                   "min_depth_m": .15, "max_depth_m": 6., "orb_features": 1800, "min_inliers": 15,
                   "reprojection_px": 3., "max_translation_m": 1.5, "max_rotation_deg": 45.,
                   "max_landmarks": 3000, "landmark_voxel_m": .08, "ray_stride": 8, "max_rays": 20000,
                   "include_grid": False, "grid": {}}


class RgbdMappingSession:
    def __init__(self, path, options=None):
        path = Path(path).expanduser().resolve()
        stereo = path.name == "stereo.json" or (path.is_dir() and (path / "stereo.json").is_file())
        if stereo:
            from studio_extra_sources import StereoMappingSource
            self.source = StereoMappingSource(path)
            self.algorithm = "stereo_sgbm_orb_pnp"
            sensor_options = {"min_depth_m": 1.5, "max_depth_m": 40., "max_translation_m": 3.,
                              "voxel_size_m": .15, "landmark_voxel_m": .15}
        else:
            self.source = RgbdSource(path)
            self.algorithm = "rgbd_orb_pnp"
            sensor_options = self.source.mapping_options
        options = {} if options is None else dict(options)
        if options.keys() - DEFAULT_OPTIONS.keys():
            raise ValueError("Unknown RGB-D mapping options: " + ", ".join(sorted(options.keys() - DEFAULT_OPTIONS.keys())))
        self.options = {**DEFAULT_OPTIONS, **sensor_options, **options}
        o = self.options
        if not isinstance(o["grid"], dict) or o["grid"].keys() - {"resolution_m", "floor_z_m", "min_obstacle_height_m",
                "max_obstacle_height_m", "floor_tolerance_m", "max_range_m", "padding_m", "max_cells", "max_rays"}:
            raise ValueError("Unknown occupancy options; frame/units/gravity come from the source contract")
        for key, maximum in {"max_frames": MAX_MAPPING_FRAMES, "max_points": 200000, "orb_features": 10000,
                             "max_landmarks": 20000, "max_rays": 200000, "depth_stride": 64, "ray_stride": 128,
                             "min_inliers": 1000}.items():
            if not isinstance(o[key], int) or isinstance(o[key], bool) or not 1 <= o[key] <= maximum:
                raise ValueError("Invalid bounded RGB-D option: " + key)
        if not np.isfinite([o[k] for k in ("min_depth_m", "max_depth_m", "reprojection_px", "max_translation_m", "max_rotation_deg", "landmark_voxel_m")]).all() or \
                not 0 < o["min_depth_m"] < o["max_depth_m"] or min(o["reprojection_px"], o["max_translation_m"], o["max_rotation_deg"], o["landmark_voxel_m"]) <= 0 or o["min_inliers"] < 6:
            raise ValueError("Invalid metric RGB-D depth/motion/inlier options")
        self.first_frame = o["first_frame"]
        if type(self.first_frame) is not int or not 0 <= self.first_frame < self.source.count:
            raise ValueError("RGB-D mapping start frame is outside the source")
        self.last_frame = min(self.first_frame + o["max_frames"], self.source.count) - 1
        preserve_coverage = self.last_frame - self.first_frame + 1 > 500
        self.cloud = VoxelCloud(o["voxel_size_m"], o["max_points"], preserve_coverage=preserve_coverage)
        self.orb = cv2.ORB_create(nfeatures=o["orb_features"])
        if self.first_frame == 0:
            self.frame_id = self.source.world["frame_id"]
            self.gravity_aligned = self.source.world["gravity_aligned"]
            self.floor_z_m = self.source.world.get("floor_z_m")
            self.world_optical = self.source.initial_flu @ OPTICAL_TO_FLU
        else:
            # The manifest alignment is for camera 0. A subrange begins in its own local camera frame.
            self.frame_id = f"camera{self.first_frame}_flu"
            self.gravity_aligned = False
            self.floor_z_m = None
            self.world_optical = OPTICAL_TO_FLU.copy()
        self.reference = None
        self.poses = []
        self.landmarks = OrderedDict()
        self.scans, self.ray_count = deque(), 0
        self.exports = {}

    def _features(self, image):
        keypoints, descriptors = self.orb.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
        return np.asarray([p.pt for p in keypoints], np.float32).reshape(-1, 2), descriptors

    def _depth_points(self, depth, pixels):
        ij = np.rint(pixels).astype(int)
        inside = (ij[:, 0] >= 0) & (ij[:, 0] < self.source.width) & (ij[:, 1] >= 0) & (ij[:, 1] < self.source.height)
        z = np.zeros(len(pixels), np.float32)
        z[inside] = depth[ij[inside, 1], ij[inside, 0]]
        keep = inside & (z >= self.options["min_depth_m"]) & (z <= self.options["max_depth_m"])
        return backproject(pixels[keep], z[keep], self.source.k), keep

    def _dense(self, image, depth, stride):
        y, x = np.mgrid[0:self.source.height:stride, 0:self.source.width:stride]
        uv = np.column_stack([x.ravel(), y.ravel()])
        points, keep = self._depth_points(depth, uv)
        colors = image[y.ravel()[keep], x.ravel()[keep], ::-1]
        return points @ self.world_optical[:3, :3].T + self.world_optical[:3, 3], colors

    @property
    def next_frame(self):
        index = self.first_frame + len(self.poses)
        return index if index <= self.last_frame else None

    def step(self, index=None):
        expected = self.next_frame
        index = expected if index is None else index
        if expected is None or index != expected:
            raise ValueError("RGB-D mapping requires every frame in order within its selected range")
        started = time.perf_counter()
        image, depth, stamp, depth_stamp = self.source.read(index)
        uv, descriptors = self._features(image)
        statistics = {"status": "initialized", "inliers": 0, "reprojection_rmse_px": None}
        valid = True
        if self.reference is not None:
            matches = _matches(self.reference["descriptors"], descriptors)
            previous_uv = np.asarray([self.reference["uv"][m.queryIdx] for m in matches]).reshape(-1, 2)
            current_uv = np.asarray([uv[m.trainIdx] for m in matches]).reshape(-1, 2)
            objects, keep = self._depth_points(self.reference["depth"], previous_uv)
            statistics = estimate_pnp(objects, current_uv[keep], self.source.k,
                    min_inliers=self.options["min_inliers"], reprojection_px=self.options["reprojection_px"])
            valid = statistics["success"]
            if valid:
                relative = np.asarray(statistics["transform"])
                angle = np.linalg.norm(cv2.Rodrigues(relative[:3, :3])[0]) * 180 / np.pi
                if np.linalg.norm(relative[:3, 3]) > self.options["max_translation_m"] or angle > self.options["max_rotation_deg"]:
                    valid = False; statistics["status"] = "motion_limit"
                else:
                    self.world_optical = self.reference["world_optical"] @ np.linalg.inv(relative)
        elif not np.any((depth >= self.options["min_depth_m"]) & (depth <= self.options["max_depth_m"])):
            raise ValueError("The initial RGB-D anchor needs valid metric depth")
        flu = self.world_optical @ OPTICAL_TO_FLU.T
        row = {"frame": index, "timestamp_ns": stamp, "depth_timestamp_ns": depth_stamp,
               "status": statistics["status"], "pose_valid": bool(valid), "units": "meters",
               "position": flu[:3, 3].tolist(), "orientation_xyzw": quaternion(flu[:3, :3]),
               "T_world_camera_flu": flu.tolist(), "inliers": int(statistics["inliers"]),
               "reprojection_rmse_px": statistics.get("reprojection_rmse_px"),
               "reference_frame": None if self.reference is None else self.reference["index"]}
        if valid:
            points, colors = self._dense(image, depth, self.options["depth_stride"])
            self.cloud.add(points, colors)
            rays, _ = self._dense(image, depth, self.options["ray_stride"])
            self.scans.append((self.world_optical[:3, 3].copy(), rays)); self.ray_count += len(rays)
            while self.ray_count > self.options["max_rays"]:
                origin, points = self.scans.popleft()
                extra = self.ray_count - self.options["max_rays"]
                if extra < len(points): self.scans.appendleft((origin, points[extra:])); self.ray_count -= extra
                else: self.ray_count -= len(points)
            feature_points, keep = self._depth_points(depth, uv)
            feature_points = feature_points @ self.world_optical[:3, :3].T + self.world_optical[:3, 3]
            if descriptors is not None:
                for point, descriptor in zip(feature_points, descriptors[keep]):
                    key = tuple(np.floor(point / self.options["landmark_voxel_m"]).astype(int))
                    self.landmarks.pop(key, None)
                    self.landmarks[key] = (point, descriptor.copy())
                    if len(self.landmarks) > self.options["max_landmarks"]: self.landmarks.popitem(last=False)
            self.reference = {"uv": uv, "descriptors": descriptors, "depth": depth,
                              "world_optical": self.world_optical.copy(), "index": index}
        row["processing_ms"] = (time.perf_counter() - started) * 1000
        self.poses.append(row)
        return {**row, "cloud_points": len(self.cloud.cells), "landmarks": len(self.landmarks)}

    def view(self, include_grid=False):
        source = self.source.info()
        cloud = self.cloud.view()
        result = {"schema_version": 1, "algorithm": self.algorithm, "kind": "rgbd_odometry_point_mapping",
                  "units": "meters", "frame_id": self.frame_id,
                  "gravity_aligned": self.gravity_aligned, "loop_closure": False,
                  "relocalization": False, "automatic_relocalization": False, "global_localization_helper": True,
                  "source": source, "source_path": str(self.source.input_path),
                  "first_frame": self.first_frame, "last_frame": self.last_frame, "next_frame": self.next_frame,
                  "poses": list(self.poses), "processed_frames": len(self.poses),
                  "accepted_poses": sum(row["pose_valid"] for row in self.poses), "cloud": cloud,
                  "cloud_retention": cloud["retention"], "cloud_voxel_size_m": cloud["voxel_size_m"],
                  "landmarks": {"points": [p.tolist() for p, _ in self.landmarks.values()],
                                "descriptors": [d.tolist() for _, d in self.landmarks.values()],
                                "descriptor": "ORB32", "max_points": self.options["max_landmarks"]},
                  "grid": None, "exports": dict(self.exports), "options": self.options,
                  "limitations": "Incremental camera odometry and bounded local point map; no loop closure, bundle adjustment or dynamic-object filtering"}
        if include_grid:
            try:
                grid_options = {"floor_z_m": self.floor_z_m, **self.options["grid"]}
                result["grid"] = build_occupancy(self.scans, units="meters", frame_id=result["frame_id"],
                        gravity_aligned=result["gravity_aligned"], **grid_options)
            except ValueError as error:
                result["grid"] = {"available": False, "reason": str(error)}
        return result

    def export(self, output_dir, include_grid=False):
        result = self.view(include_grid)
        if not result["accepted_poses"] or not result["cloud"]["points"]:
            raise ValueError("Run accepted RGB-D frames before exporting a map")
        if include_grid and not result["grid"].get("available"):
            raise ValueError("Nav2 export refused: " + result["grid"]["reason"])
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=False)
        self.exports = {"directory": str(directory), "ply": write_ply(directory / "cloud.ply", result["cloud"])}
        trajectory = directory / "trajectory.tum"
        with trajectory.open("x", encoding="utf-8") as stream:
            stream.write("# exact timestamp, T_world_camera_flu, meters; quaternion xyzw\n")
            for row in self.poses:
                if not row["pose_valid"]: continue
                seconds, ns = divmod(abs(row["timestamp_ns"]), 1000000000)
                timestamp = ("-" if row["timestamp_ns"] < 0 else "") + f"{seconds}.{ns:09d}"
                stream.write(" ".join([timestamp, *(f"{v:.12g}" for v in [*row["position"], *row["orientation_xyzw"]])]) + "\n")
        self.exports["trajectory_tum"] = str(trajectory)
        landmark_path = directory / "landmarks.npz"
        np.savez_compressed(landmark_path, points=np.asarray(result["landmarks"]["points"]).reshape(-1, 3),
                            descriptors=np.asarray(result["landmarks"]["descriptors"], np.uint8).reshape(-1, 32))
        self.exports["landmarks_npz"] = str(landmark_path)
        if include_grid: self.exports["nav2"] = export_nav2(result["grid"], directory)
        metadata = {key: value for key, value in result.items() if key not in {"cloud", "landmarks", "grid"}}
        metadata.update(complete=True, exports=self.exports, cloud_points=len(result["cloud"]["points"]),
                        landmark_count=len(result["landmarks"]["points"]))
        if result["grid"] is not None: metadata["grid_metadata"] = {k:v for k,v in result["grid"].items() if k != "data"}
        metadata_path = directory / "mapping.json"
        metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        self.exports["metadata"] = str(metadata_path)
        return dict(self.exports)


def run_rgbd_mapping(path, options=None, output_dir=None):
    session = RgbdMappingSession(path, options)
    while session.next_frame is not None:
        session.step()
    if output_dir is not None: session.export(output_dir, session.options["include_grid"])
    return session.view(session.options["include_grid"])


def localize_frame(image, camera, saved_map, *, min_inliers=20, reprojection_px=3.):
    """Explicit global RGB->saved 3D ORB map localization; no map update/loop closure."""
    k = _intrinsics(camera)
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (camera["height"], camera["width"], 3):
        raise ValueError("Localization RGB must match its rectified pinhole calibration")
    if isinstance(saved_map, (str, Path)):
        folder = Path(saved_map)
        metadata = json.loads((folder / "mapping.json").read_text(encoding="utf-8"))
        if metadata.get("complete") is not True or metadata.get("units") != "meters":
            raise ValueError("Localization needs a complete, metric saved map")
        with np.load(folder / "landmarks.npz", allow_pickle=False) as archive:
            points, descriptors = archive["points"], archive["descriptors"]
    else:
        metadata = saved_map
        if metadata.get("units") != "meters": raise ValueError("Localization needs metric stored landmarks")
        points = np.asarray(metadata["landmarks"]["points"], float).reshape(-1, 3)
        descriptors = np.asarray(metadata["landmarks"]["descriptors"])
        if descriptors.size == 0: descriptors = np.empty((0, 32), np.uint8)
    if not isinstance(metadata.get("frame_id"), str) or not metadata["frame_id"]:
        raise ValueError("Stored landmark map needs an explicit world frame")
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or descriptors.shape != (len(points), 32) or \
            not np.issubdtype(descriptors.dtype, np.integer) or np.any(descriptors < 0) or np.any(descriptors > 255):
        raise ValueError("Stored ORB map needs finite XYZ and matching 32-byte descriptors")
    orb = cv2.ORB_create(nfeatures=2500)
    keypoints, query = orb.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None)
    matches = _matches(query, descriptors.astype(np.uint8))
    objects = np.asarray([points[m.trainIdx] for m in matches]).reshape(-1, 3)
    pixels = np.asarray([keypoints[m.queryIdx].pt for m in matches]).reshape(-1, 2)
    estimate = estimate_pnp(objects, pixels, k, min_inliers=min_inliers, reprojection_px=reprojection_px)
    result = {"kind": "visual_map_localization", "algorithm": "orb_global_pnp", "units": "meters",
              "frame_id": metadata.get("frame_id"), "pose_valid": estimate["success"], "matches": len(matches),
              "inliers": estimate["inliers"], "status": "localized" if estimate["success"] else estimate["status"],
              "reprojection_rmse_px": estimate.get("reprojection_rmse_px"), "loop_closure": False,
              "map_updated": False, "robot_commands": False}
    if estimate["success"]:
        pose = np.linalg.inv(np.asarray(estimate["transform"])) @ OPTICAL_TO_FLU.T
        result.update(T_world_camera_flu=pose.tolist(), position=pose[:3, 3].tolist(), orientation_xyzw=quaternion(pose[:3, :3]))
    return result
