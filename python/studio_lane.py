"""Pinned, optional TwinLiteNet road/lane segmentation on CPU.

Architecture/weights/license come from the author's MIT-licensed repository:
https://github.com/chequanghuy/TwinLiteNet/tree/524141821c373c886443cf4254e3e87787c2c55e
Preprocessing follows that revision's test_image.py: resize 640x360, BGR->RGB,
NCHW float32 /255; no ImageNet normalization, letterbox or lane fitting.
The original demo chooses each binary head's argmax and displays lanes last.
Here those class IDs are restored with nearest-neighbor sampling to the input.

Importing this adapter does not import torch, run upstream code or download.
Only the exact checksum-pinned architecture bytes are executed at construction;
the checkpoint is loaded with weights_only=True from verified in-memory bytes.
"""
from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import time
import types

import cv2
import numpy as np
from studio_paths import STATE_ROOT

MODEL_ID = "twinlitenet"
REVISION = "524141821c373c886443cf4254e3e87787c2c55e"
UPSTREAM = f"https://github.com/chequanghuy/TwinLiteNet/tree/{REVISION}"
MODEL_DIRECTORY = STATE_ROOT / ".cache" / "models" / MODEL_ID
MODEL_SPEC = {
    "name": "TwinLiteNet / BDD100K drivable + lane",
    "task": "segmentation",
    "class_scope": "BDD100K binary drivable-area and lane-line heads; lane wins overlap; no lane instances or metric geometry",
    "upstream": UPSTREAM,
    "revision": REVISION,
    "license": "MIT (upstream repository); BDD100K dataset terms are separate",
    "license_url": f"https://github.com/chequanghuy/TwinLiteNet/blob/{REVISION}/LICENSE",
    "runtime_modules": ["torch", "cv2"],
    "provider": "PyTorch / CPU",
    "preprocessing": "Author demo: RGB, direct resize640x360, NCHW float32/255; independent binary argmax heads; nearest restore",
    "artifacts": [
        {"filename": filename, "url": f"https://raw.githubusercontent.com/chequanghuy/TwinLiteNet/{REVISION}/{source}",
         "bytes": size, "sha256": digest}
        for filename, source, size, digest in [
            ("best.pth", "pretrained/best.pth", 1837662,
             "98ffc6c8abc98fda72052117249ce4e2dbc85e58cfcfc6ee2d42f5398c772463"),
            ("TwinLite.py", "model/TwinLite.py", 15128,
             "dd0f4e7f390f6468d692596543a60cdb219eb26924fb956df8a91ff716268c27"),
            ("LICENSE", "LICENSE", 1072,
             "bfc5776e65f14d8b5a238c6794a095185ed27e5c278bf2f534efaab73c13ee43")
        ]
    ]
}

CLASSES = (
    {"id": 0, "name": "background", "color_rgb": [38, 42, 51]},
    {"id": 1, "name": "drivable_area", "color_rgb": [66, 190, 110]},
    {"id": 2, "name": "lane_line", "color_rgb": [255, 215, 55]},
)


def _verified_files(folder):
    result = {}
    for artifact in MODEL_SPEC["artifacts"]:
        path = folder / artifact["filename"]
        if not path.is_file() or path.stat().st_size != artifact["bytes"]:
            raise ValueError("TwinLiteNet artifacts are missing or fail pinned size/checksum verification")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
            raise ValueError("TwinLiteNet artifact failed pinned size/checksum verification: " + artifact["filename"])
        result[artifact["filename"]] = data
    return result


def valid_artifacts(folder=None):
    try:
        _verified_files(MODEL_DIRECTORY if folder is None else Path(folder))
        return True
    except (ValueError, OSError):
        return False


def preprocess(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or \
            image.shape[2] != 3 or not min(image.shape[:2]):
        raise ValueError("TwinLiteNet requires a nonempty uint8 BGR camera image")
    resized = cv2.resize(image, (640, 360), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(resized[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.


def combine_masks(drivable, lane, output_shape):
    """Keep binary class IDs intact; lanes take priority where heads overlap."""
    if drivable.ndim != 2 or lane.shape != drivable.shape or not min(drivable.shape) or \
            not np.isin(drivable, (0, 1)).all() or not np.isin(lane, (0, 1)).all():
        raise ValueError("TwinLiteNet requires two matching binary head masks")
    height, width = output_shape
    if min(height, width) <= 0:
        raise ValueError("TwinLiteNet output dimensions must be positive")
    mask = drivable.astype(np.uint8, copy=True)
    mask[lane != 0] = 2
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)


def _binary_logits(logits):
    if logits.ndim != 3 or logits.shape[0] != 2 or not min(logits.shape[1:]) or not np.isfinite(logits).all():
        raise ValueError("TwinLiteNet requires finite two-class logits")
    # Two classes only: strict > preserves argmax's first-class tie rule.
    # Avoid the generic channel-reduction kernel on CPU.
    return np.greater(logits[1], logits[0]).astype(np.uint8)


class LaneSegmentation:
    def __init__(self, path=None):
        files = _verified_files(MODEL_DIRECTORY if path is None else Path(path))
        try:
            import torch
        except (ImportError, OSError, RuntimeError) as error:
            raise ValueError("TwinLiteNet requires a working optional PyTorch CPU runtime") from error
        self.torch = torch
        self.threads = min(4, max(1, os.cpu_count() or 1))
        torch.set_num_threads(self.threads)
        # The pinned author file only imports torch and defines the network.
        # Execute the verified bytes, not a path that could change after hash checking.
        module = types.ModuleType("studio_twinlitenet_" + REVISION)
        source_path = (MODEL_DIRECTORY if path is None else Path(path)) / "TwinLite.py"
        module.__file__ = str(source_path)
        exec(compile(files["TwinLite.py"], str(source_path), "exec"), module.__dict__)
        self.net = module.TwinLiteNet()
        state = torch.load(io.BytesIO(files["best.pth"]), map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not state or not all(isinstance(key, str) for key in state):
            raise ValueError("Unexpected TwinLiteNet checkpoint structure")
        # The official training checkpoint is an nn.DataParallel state_dict.
        state = {key.removeprefix("module."): value for key, value in state.items()}
        self.net.load_state_dict(state, strict=True)
        self.net.eval()

    def predict(self, image):
        started = time.perf_counter()
        batch = self.torch.from_numpy(preprocess(image))
        with self.torch.inference_mode():
            output = self.net(batch)
            if not isinstance(output, (tuple, list)) or len(output) != 2 or \
                    any(tuple(head.shape) != (1, 2, 360, 640) for head in output):
                raise ValueError("Unexpected TwinLiteNet binary-head output shape")
            drivable, lane = (_binary_logits(head[0].cpu().numpy()) for head in output)
        mask = combine_masks(drivable, lane, image.shape[:2])
        return mask, {
            "available": True, "kind": "prediction", "task": "segmentation", "source": "twinlitenet_bdd100k",
            "model": MODEL_ID, "weights_sha256": MODEL_SPEC["artifacts"][0]["sha256"],
            "model_code_sha256": MODEL_SPEC["artifacts"][1]["sha256"],
            "classes": [{**entry, "color_rgb": list(entry["color_rgb"])} for entry in CLASSES],
            "class_scope": MODEL_SPEC["class_scope"], "provider": MODEL_SPEC["provider"],
            "processing_ms": (time.perf_counter() - started) * 1000,
            "threads": self.threads, "input_size": [640, 360], "upstream_revision": REVISION,
            "preprocessing": MODEL_SPEC["preprocessing"], "lane_priority_on_overlap": True,
            "license": MODEL_SPEC["license"], "license_url": MODEL_SPEC["license_url"],
        }
