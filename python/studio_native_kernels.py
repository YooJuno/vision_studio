"""Typed NumPy views into the C++ runtime. Standalone source tools can use fallbacks."""

import ctypes as c
import os
from pathlib import Path
import sys

import numpy as np

from studio_paths import RESOURCE_ROOT


def _load():
    path = os.environ.get("VISION_STUDIO_KERNEL_LIBRARY")
    if not path and (RESOURCE_ROOT / "release.json").is_file():
        filename = {
            "win32": "vision_kernels.dll",
            "darwin": "libvision_kernels.dylib",
        }.get(sys.platform, "libvision_kernels.so")
        path = RESOURCE_ROOT / "native" / filename
    if not path:
        return None
    lib = c.CDLL(str(Path(path)))
    lib.studio_kernel_version.restype = c.c_int
    if lib.studio_kernel_version() != 1:
        raise RuntimeError("Vision Studio native library ABI mismatch")
    integers = np.ctypeslib.ndpointer(np.int32, flags=("C_CONTIGUOUS", "ALIGNED"))
    doubles = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED"))
    mutable_doubles = np.ctypeslib.ndpointer(np.float64, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    occupancy = np.ctypeslib.ndpointer(np.int8, flags=("C_CONTIGUOUS", "ALIGNED", "WRITEABLE"))
    blocked = np.ctypeslib.ndpointer(np.uint8, flags=("C_CONTIGUOUS", "ALIGNED"))
    integer_pointer = c.POINTER(c.c_int)
    lib.studio_match_2d.argtypes = [
        doubles, integers, c.c_int, doubles, integers, c.c_int, c.c_double, c.c_int, integers,
    ]
    lib.studio_carve_rays.argtypes = [occupancy, c.c_int, c.c_int, integers, integers, c.c_int]
    lib.studio_kalman_predict.argtypes = [mutable_doubles, mutable_doubles, c.c_double]
    lib.studio_kalman_correct.argtypes = [mutable_doubles, mutable_doubles, doubles]
    lib.studio_astar.argtypes = [
        blocked, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int, c.c_int,
        integers, integer_pointer, integer_pointer, c.POINTER(c.c_double),
    ]
    for function in (lib.studio_match_2d, lib.studio_carve_rays, lib.studio_astar,
                     lib.studio_kalman_predict, lib.studio_kalman_correct):
        function.restype = c.c_int
    return lib


LIBRARY = _load()


def kalman_predict(state, covariance, dt):
    if LIBRARY.studio_kalman_predict(state, covariance, dt):
        raise RuntimeError("C++ Kalman prediction failed")


def kalman_correct(state, covariance, measurement):
    if LIBRARY.studio_kalman_correct(state, covariance, measurement):
        raise RuntimeError("C++ Kalman measurement update failed")


def match_2d(tracks, detections, threshold, optimal):
    if not tracks or not detections:
        return []
    classes = {}

    def arrays(objects):
        boxes, labels = zip(*objects)
        ids = [classes.setdefault(label, len(classes)) for label in labels]
        return np.ascontiguousarray(boxes, dtype=np.float64), np.asarray(ids, dtype=np.int32)

    track_boxes, track_ids = arrays(tracks)
    detection_boxes, detection_ids = arrays(detections)
    assignments = np.empty(len(tracks), np.int32)
    status = LIBRARY.studio_match_2d(track_boxes, track_ids, len(tracks), detection_boxes,
                                     detection_ids, len(detections), threshold, bool(optimal), assignments)
    if status:
        raise RuntimeError(f"C++ tracking association failed ({status})")
    return [(row, int(column)) for row, column in enumerate(assignments) if column >= 0]


def carve_rays(cells, starts, ends):
    height, width = cells.shape
    starts = np.ascontiguousarray(starts, dtype=np.int32)
    ends = np.ascontiguousarray(ends, dtype=np.int32)
    status = LIBRARY.studio_carve_rays(cells, width, height, starts, ends, len(ends))
    if status:
        raise RuntimeError(f"C++ occupancy ray update failed ({status})")


def astar(blocked, start, goal, budget):
    blocked = np.ascontiguousarray(blocked, dtype=np.uint8)
    height, width = blocked.shape
    route = np.empty(min(width * height, budget), np.int32)
    count, expanded, length = c.c_int(), c.c_int(), c.c_double()
    status = LIBRARY.studio_astar(blocked, width, height, *start, *goal, budget, route,
                                  c.byref(count), c.byref(expanded), c.byref(length))
    if status < 0:
        raise RuntimeError(f"C++ path planning failed ({status})")
    xy = np.column_stack((route[:count.value] % width, route[:count.value] // width))
    return status, xy, expanded.value, length.value
