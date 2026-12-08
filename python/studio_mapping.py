"""Bounded metric map utilities: voxel cloud, conservative 2D rays and offline A*.

No robot commands, ROS node, loop closure or localization engine is started.
The PGM/YAML format follows nav2_map_server's trinary map contract.
"""
from __future__ import annotations
from collections import OrderedDict
import heapq
import json
import math
from pathlib import Path

import cv2
import numpy as np
import yaml
import studio_native_kernels as native


def metric_frame(units, gravity_aligned, frame_id):
    if units != "meters" or gravity_aligned is not True or not isinstance(frame_id, str) or not frame_id:
        raise ValueError("Occupancy/navigation requires metric meters and an explicitly gravity-aligned named frame")


class VoxelCloud:
    def __init__(self, voxel_size_m=.05, max_points=20000, *, preserve_coverage=False):
        if not np.isfinite(voxel_size_m) or voxel_size_m <= 0 or not isinstance(max_points, int) or not 1 <= max_points <= 200000:
            raise ValueError("Choose a positive metric voxel size and bounded point count")
        self.voxel_size_m, self.max_points = float(voxel_size_m), max_points
        self.preserve_coverage = preserve_coverage
        self.cells = OrderedDict()
        self.dropped = 0

    def _keys(self, points):
        # Center coarsening cells at the origin so even a one-point budget can merge opposite sides.
        offset = .5 if self.preserve_coverage else 0.
        return np.floor(points / self.voxel_size_m + offset).astype(np.int64)

    def _merge_coverage(self, keys, points, colors, counts):
        for key, point, color, count in zip(map(tuple, keys), points, colors, counts):
            previous = self.cells.get(key)
            if previous is None:
                # A retained centroid must not keep the entire scan array alive.
                self.cells[key] = (point.copy(), color.copy(), count)
                continue
            old_point, old_color, old_count = previous
            count += old_count
            previous_fraction = old_count / count
            self.cells[key] = (old_point * previous_fraction + point * (1 - previous_fraction),
                               old_color * previous_fraction + color * (1 - previous_fraction), count)

    def add(self, points, colors_rgb):
        points, colors = np.asarray(points, float), np.asarray(colors_rgb)
        if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape or not np.isfinite(points).all() or \
                not np.isfinite(colors).all() or np.any(colors < 0) or np.any(colors > 255):
            raise ValueError("Cloud needs finite metric XYZ and matching RGB byte colors")
        keys = self._keys(points)
        # Average a scan's contributions before touching bounded persistent state.
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        count = np.bincount(inverse)
        xyz = np.column_stack([np.bincount(inverse, weights=points[:, i]) / count for i in range(3)])
        rgb = np.column_stack([np.bincount(inverse, weights=colors[:, i]) / count for i in range(3)])
        if self.preserve_coverage:
            self._merge_coverage(unique, xyz, rgb, count)
            while len(self.cells) > self.max_points:
                self.voxel_size_m *= 2
                centers, colors, counts = zip(*self.cells.values())
                self.cells.clear()
                self._merge_coverage(self._keys(np.asarray(centers)), centers, colors, counts)
            return

        for key, point, color in zip(map(tuple, unique), xyz, rgb):
            if key in self.cells:
                old_point, old_color, weight = self.cells.pop(key)
                weight = min(weight, 100)
                self.cells[key] = ((old_point * weight + point) / (weight + 1),
                                   (old_color * weight + color) / (weight + 1), weight + 1)
            else:
                self.cells[key] = (point, color, 1)
            if len(self.cells) > self.max_points:
                self.cells.popitem(last=False)
                self.dropped += 1

    def view(self):
        return {"units": "meters", "points": [p.tolist() for p, _, _ in self.cells.values()],
                "colors_rgb": [np.rint(c).astype(np.uint8).tolist() for _, c, _ in self.cells.values()],
                "voxel_size_m": self.voxel_size_m, "max_points": self.max_points,
                "dropped_voxels": self.dropped,
                "retention": "adaptive voxel coarsening for route coverage" if self.preserve_coverage
                             else "bounded recently observed voxels"}


def _ray_cells(x0, y0, x1, y1):
    """Bresenham cells, including both endpoints."""
    dx, dy = abs(x1 - x0), -abs(y1 - y0)
    sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
    error = dx + dy
    while True:
        yield x0, y0
        if x0 == x1 and y0 == y1:
            break
        twice = 2 * error
        if twice >= dy:
            error += dy; x0 += sx
        if twice <= dx:
            error += dx; y0 += sy


def build_occupancy(scans, *, resolution_m=.1, floor_z_m=None, min_obstacle_height_m=.15,
                    max_obstacle_height_m=2., floor_tolerance_m=.10, max_range_m=8.,
                    padding_m=.3, max_cells=500000, max_rays=20000, units="meters",
                    gravity_aligned=False, frame_id="map"):
    """scans=[(camera_origin_xyz, measured_world_points_Nx3), ...].

    Occupied endpoints are inserted first. Every ray stops at the first known
    obstacle; no floor ray clears an occupied cell or the unseen space behind it.
    Overhead and below-floor returns give no free-space evidence.
    """
    metric_frame(units, gravity_aligned, frame_id)
    values = [resolution_m, min_obstacle_height_m, max_obstacle_height_m, floor_tolerance_m,
              max_range_m, padding_m]
    if floor_z_m is None or not np.isfinite([floor_z_m, *values]).all() or resolution_m <= 0 or \
            not 0 <= min_obstacle_height_m < max_obstacle_height_m or floor_tolerance_m < 0 or \
            max_range_m <= 0 or padding_m < 0 or not 1 <= max_cells <= 4000000 or not 1 <= max_rays <= 200000:
        raise ValueError("Occupancy needs an explicit floor Z and valid bounded metric grid options")
    origins, endpoints, obstacles = [], [], []
    for origin, points in scans:
        origin, points = np.asarray(origin, float), np.asarray(points, float)
        if origin.shape != (3,) or points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(origin).all() or not np.isfinite(points).all():
            raise ValueError("Every scan needs a finite camera origin and Nx3 world endpoints")
        height = points[:, 2] - floor_z_m
        keep = (height >= -floor_tolerance_m) & (height <= max_obstacle_height_m) & \
               (np.linalg.norm(points - origin, axis=1) <= max_range_m)
        selected = points[keep]
        origins.extend([origin] * len(selected)); endpoints.extend(selected)
        obstacles.extend(height[keep] >= min_obstacle_height_m)
    if not endpoints:
        raise ValueError("No height/range-valid depth observations for occupancy")
    origin_array, endpoint_array = np.asarray(origins), np.asarray(endpoints)
    obstacle_array = np.asarray(obstacles, bool)
    xy = np.vstack([origin_array[:, :2], endpoint_array[:, :2]])
    lower = np.floor((xy.min(0) - padding_m) / resolution_m) * resolution_m
    upper = np.ceil((xy.max(0) + padding_m) / resolution_m) * resolution_m
    size = np.maximum(1, np.ceil((upper - lower) / resolution_m).astype(int) + 1)
    width, height = map(int, size)
    if width * height > max_cells:
        raise ValueError("Occupancy bounds exceed max_cells; choose coarser resolution or a smaller range")
    data = np.full((height, width), -1, np.int8)
    starts = np.floor((origin_array[:, :2] - lower) / resolution_m).astype(int)
    ends = np.floor((endpoint_array[:, :2] - lower) / resolution_m).astype(int)
    occupied = ends[obstacle_array]
    if len(occupied):
        data[occupied[:, 1], occupied[:, 0]] = 100
    # Bound free-space rays without discarding any observed obstacle endpoint.
    if len(ends) > max_rays:
        selected = np.linspace(0, len(ends) - 1, max_rays, dtype=int)
        starts, ends = starts[selected], ends[selected]
    if native.LIBRARY is not None:
        native.carve_rays(data, starts, ends)
    else:
        for (x0, y0), (x1, y1) in zip(starts, ends):
            for x, y in _ray_cells(int(x0), int(y0), int(x1), int(y1)):
                if data[y, x] == 100:
                    break
                data[y, x] = 0
    return {"available": True, "units": "meters", "frame_id": frame_id, "gravity_aligned": True,
            "width": width, "height": height, "resolution_m": float(resolution_m),
            "origin": [float(lower[0]), float(lower[1]), 0.], "origin_yaw_rad": 0.,
            "data": data.ravel().astype(int).tolist(), "layout": "x-fastest, bottom row first (+Y)",
            "unknown": -1, "free": 0, "occupied": 100, "ray_count": len(ends),
            "ray_backend": "cpp" if native.LIBRARY is not None else "python",
            "floor_z_m": float(floor_z_m), "min_obstacle_height_m": min_obstacle_height_m,
            "max_obstacle_height_m": max_obstacle_height_m,
            "method": "height-filtered measured-depth rays; occupied dominates; no probabilistic/dynamic clearing"}


def grid_array(grid):
    metric_frame(grid.get("units"), grid.get("gravity_aligned"), grid.get("frame_id"))
    width, height = grid.get("width"), grid.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or min(width, height) <= 0 or width * height > 4000000:
        raise ValueError("Invalid bounded occupancy dimensions")
    data = np.asarray(grid.get("data"))
    if data.size != width * height or not np.isin(data, (-1, 0, 100)).all():
        raise ValueError("Occupancy must distinguish -1 unknown, 0 free, 100 occupied")
    origin = np.asarray(grid.get("origin"), float)
    resolution = grid.get("resolution_m", 0)
    if origin.shape != (3,) or not np.isfinite(origin).all() or not np.isfinite(resolution) or resolution <= 0 or \
            grid.get("origin_yaw_rad", 0) != 0:
        raise ValueError("This grid needs finite origin, positive resolution and zero yaw")
    return data.reshape(height, width).astype(np.int8)


def export_nav2(grid, output_dir, name="map"):
    data = grid_array(grid)
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("Choose a plain map filename")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    pgm, metadata = directory / (name + ".pgm"), directory / (name + ".yaml")
    if pgm.exists() or metadata.exists():
        raise FileExistsError("Map exports never overwrite existing files")
    pixels = np.full(data.shape, 205, np.uint8)
    pixels[data == 0] = 254; pixels[data == 100] = 0
    pgm.write_bytes(f"P5\n{grid['width']} {grid['height']}\n255\n".encode() + np.flipud(pixels).tobytes())
    config = {"image": pgm.name, "mode": "trinary", "resolution": grid["resolution_m"],
              "origin": [*grid["origin"][:2], 0.], "negate": 0, "occupied_thresh": .65, "free_thresh": .196}
    metadata.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return {"pgm": str(pgm), "yaml": str(metadata), "frame_id": grid["frame_id"],
            "note": "Offline map files only; Nav2/AMCL and robot motion are not started"}


def astar_path(grid, start_xy_m, goal_xy_m, *, inflation_radius_m=.2, allow_unknown=False, max_expansions=200000):
    data = grid_array(grid)
    if not np.isfinite(inflation_radius_m) or inflation_radius_m < 0 or not 1 <= max_expansions <= 1000000:
        raise ValueError("Invalid bounded path preview options")
    resolution = grid["resolution_m"]
    radius = int(math.ceil(inflation_radius_m / resolution + .5)) if inflation_radius_m else 0
    if radius > max(data.shape):
        return {"success": False, "status": "inflation_covers_map", "path": [], "robot_commands": False}
    obstacles = (data == 100).astype(np.uint8)
    if radius:
        yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
        # Occupied cells are squares, not zero-size points at cell centers.
        dx, dy = np.maximum(np.abs(xx) - .5, 0), np.maximum(np.abs(yy) - .5, 0)
        kernel = (dx*dx + dy*dy <= (inflation_radius_m / resolution)**2 + 1e-12).astype(np.uint8)
        obstacles = cv2.dilate(obstacles, kernel)
        # The footprint may not extend outside the observed map bounds.
        margin = max(0, int(math.ceil(inflation_radius_m / resolution - .5)))
        if margin:
            obstacles[:margin] = 1; obstacles[-margin:] = 1; obstacles[:, :margin] = 1; obstacles[:, -margin:] = 1
    blocked = obstacles.astype(bool) | ((data < 0) & (not allow_unknown))
    origin = np.asarray(grid["origin"][:2])
    def cell(position):
        value = np.asarray(position, float)
        if value.shape != (2,) or not np.isfinite(value).all():
            raise ValueError("Path endpoints must be finite metric XY")
        x, y = np.floor((value - origin) / resolution).astype(int)
        return int(x), int(y)
    start, goal = cell(start_xy_m), cell(goal_xy_m)
    width, height = grid["width"], grid["height"]
    result = {"success": False, "status": "no_path", "path": [], "frame_id": grid["frame_id"],
              "units": "meters", "unknown_blocked": not allow_unknown, "inflation_radius_m": inflation_radius_m,
              "robot_commands": False, "expanded": 0, "search_backend": "cpp" if native.LIBRARY is not None else "python"}
    if any(not (0 <= x < width and 0 <= y < height) for x, y in (start, goal)):
        return {**result, "status": "outside_map"}
    if any(blocked[y, x] for x, y in (start, goal)):
        return {**result, "status": "blocked_endpoint"}
    if native.LIBRARY is not None:
        status, cells, expanded, distance = native.astar(blocked, start, goal, max_expansions)
        if status == 1:
            return {**result, "success": True, "status": "planned", "expanded": expanded,
                    "length_m": distance * resolution, "path": (origin + (cells + .5) * resolution).tolist()}
        return {**result, "expanded": expanded, "status": "budget_exceeded" if status == 2 else "no_path"}
    queue = [(math.dist(start, goal), 0., start)]
    cost, parent, closed = {start: 0.}, {}, set()
    while queue and len(closed) < max_expansions:
        _, distance, current = heapq.heappop(queue)
        if current in closed: continue
        closed.add(current)
        if current == goal:
            path = [goal]
            while path[-1] != start: path.append(parent[path[-1]])
            path.reverse()
            return {**result, "success": True, "status": "planned", "expanded": len(closed),
                    "length_m": distance * resolution,
                    "path": [(origin + (np.asarray(p) + .5) * resolution).tolist() for p in path]}
        x, y = current
        for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
            nx, ny = x + dx, y + dy
            if not (0 <= nx < width and 0 <= ny < height) or blocked[ny, nx]: continue
            if dx and dy and (blocked[y, nx] or blocked[ny, x]): continue
            neighbor = nx, ny
            proposed = distance + (math.sqrt(2) if dx and dy else 1.)
            if proposed >= cost.get(neighbor, math.inf): continue
            cost[neighbor], parent[neighbor] = proposed, current
            heapq.heappush(queue, (proposed + math.dist(neighbor, goal), proposed, neighbor))
    return {**result, "expanded": len(closed), "status": "budget_exceeded" if queue else "no_path"}


def write_ply(path, cloud):
    path = Path(path)
    if cloud.get("units") != "meters":
        raise ValueError("PLY export requires explicit metric cloud units")
    points, colors = np.asarray(cloud["points"], float).reshape(-1, 3), np.asarray(cloud["colors_rgb"]).reshape(-1, 3)
    if points.shape != colors.shape or not np.isfinite(points).all() or not np.isfinite(colors).all() or np.any(colors < 0) or np.any(colors > 255):
        raise ValueError("PLY needs finite XYZ and matching RGB byte colors")
    with path.open("x", encoding="ascii", newline="\n") as output:
        output.write(f"ply\nformat ascii 1.0\ncomment units meters\nelement vertex {len(points)}\n"
                     "property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for point, color in zip(points, colors):
            output.write(" ".join([*(f"{v:.8g}" for v in point), *(str(int(v)) for v in color)]) + "\n")
    return str(path)
