"""Reproducible worker benchmarks; no downloads, image exports, or GUI required."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import math
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tempfile
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
VIEWS = ("rgb", "annotation", "pphumanseg", "deeplabv3_mobilenet")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def stats(values):
    """Linear-interpolated percentiles, with explicit empty-sample handling."""
    values = sorted(float(v) for v in values)
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("Timing samples must be finite and nonnegative")
    if not values:
        return {"count": 0, "p50_ms": None, "p95_ms": None}
    def percentile(p):
        index = (len(values) - 1) * p
        lo, hi = math.floor(index), math.ceil(index)
        return values[lo] + (values[hi] - values[lo]) * (index - lo)
    return {"count": len(values), "p50_ms": percentile(.5), "p95_ms": percentile(.95),
            "min_ms": values[0], "max_ms": values[-1], "total_ms": sum(values)}


def summarize(samples):
    measured = [s for s in samples if s["phase"] != "warmup"]
    warm = [s for s in measured if s["phase"] == "warm"]
    stages = sorted({key for sample in warm for key in sample.get("stages_ms", {})})
    return {"first": stats([s["wall_ms"] for s in measured if s["phase"] == "first"]),
            "warm": stats([s["wall_ms"] for s in warm]),
            "all": stats([s["wall_ms"] for s in measured]),
            "stages_warm": {key: stats([s["stages_ms"][key] for s in warm
                                        if key in s.get("stages_ms", {})]) for key in stages},
            "failure_count": sum(not s["success"] for s in measured),
            "invalid_pose_count": sum(s.get("pose_valid") is False for s in measured),
            "pose_status_counts": dict(Counter(s["pose_status"] for s in measured if "pose_status" in s)),
            "payload_bytes": sorted({s.get("payload_bytes", 0) for s in measured}),
            "preview_sizes": sorted({tuple(s["preview_size"]) for s in measured if "preview_size" in s}),
            "cache_hits": {key: sum(bool(s.get(key)) for s in warm) for key in
                           ("frame_cache_hit", "temporal_cache_hit", "segmentation_cache_hit")},
            "max_cache_bytes": max((s.get("cache_bytes", 0) for s in measured), default=0)}


class Client:
    def __init__(self, transport, seed=0, threads=None):
        self.transport = transport
        if transport == "engine":
            from studio_worker import Engine
            cv2.setRNGSeed(seed)
            if threads is not None:
                cv2.setNumThreads(threads)
            self.engine = Engine()
        else:
            self.errors = tempfile.TemporaryFile()
            setup = ("import sys,cv2;sys.path.insert(0,sys.argv[1]);"
                     "cv2.setRNGSeed(int(sys.argv[2]));"
                     "cv2.setNumThreads(int(sys.argv[3])) if sys.argv[3] else None;"
                     "from studio_worker import main;main()")
            self.process = subprocess.Popen([sys.executable, "-c", setup, str(ROOT / "python"),
                                             str(seed), "" if threads is None else str(threads)],
                                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                            stderr=self.errors, cwd=ROOT)

    def call(self, request):
        if self.transport == "engine":
            return self.engine.handle(request)
        from studio_worker import exact
        payload = json.dumps(request, allow_nan=False).encode()
        self.process.stdin.write(struct.pack("<I", len(payload)) + payload)
        self.process.stdin.flush()
        size, = struct.unpack("<I", exact(self.process.stdout, 4))
        if size > 64 * 1024 * 1024:
            raise ValueError("Worker returned an invalid JSON size")
        response = json.loads(exact(self.process.stdout, size))
        pixels = exact(self.process.stdout, response.get("image_bytes", 0))
        if not response.get("ok", False):
            raise ValueError(response.get("error", "Worker request failed"))
        return response, pixels

    def close(self):
        if self.transport == "engine":
            source = self.engine.source
            if source is not None and hasattr(source, "close"):
                source.close()
        else:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
            self.process.stdout.close()
            self.errors.close()


def open_request(source, scenario):
    return {"op": "demo", "scenario": scenario} if source == "demo" else {"op": "open", "path": source}


def source_identity(source, scenario, frames, repeat_index):
    """Hash used frames/sidecars outside measured time; unused images are excluded."""
    client = Client("engine")
    try:
        metadata, _ = client.call(open_request(source, scenario))
        obj = client.engine.source
        indices = sorted(set(range(min(frames, obj.count))) | {min(repeat_index, obj.count - 1)})
        identity = {"metadata": metadata["source"], "indices": indices,
                    "timestamps_ns": [int(obj.timestamp_ns(i)) if hasattr(obj, "timestamp_ns")
                                      else round(obj.time(i) * 1e9) for i in indices]}
        files = set()
        if source != "demo":
            path = Path(source).resolve()
            base = path if path.is_dir() else path.parent
            if path.is_file():
                files.add(path)
            else:
                paths = getattr(obj, "paths", None)
                if paths:
                    files.update(Path(paths[i]).resolve() for i in indices)
                # Include common manifest/calibration/timing files, plus matched
                # frame annotations. Dataset-wide point clouds are not read.
                files.update(p.resolve() for p in path.iterdir() if p.is_file() and
                             p.suffix.lower() in {".json", ".txt", ".csv", ".yaml", ".yml"})
                for attr in ("labels", "masks", "per_image_calibration"):
                    folder = getattr(obj, attr, None)
                    if folder and paths:
                        for i in indices:
                            files.update(p.resolve() for p in Path(folder).glob(Path(paths[i]).stem + ".*")
                                         if p.is_file())
            identity["files"] = [{"path": p.relative_to(base).as_posix() if p.is_relative_to(base) else p.name,
                                   "bytes": p.stat().st_size, "sha256": digest(p)} for p in sorted(files)]
        fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        name = "demo:" + scenario if source == "demo" else Path(source).name
        return {"id": name, "fingerprint": fingerprint, **identity,
                "fingerprint_scope": "selected camera frames, loaded metadata/timestamps, root sidecars and matched annotations"}
    finally:
        client.close()


def measure(client, request, phase):
    start = time.perf_counter()
    try:
        response, pixels = client.call(request)
    except Exception as error:
        return {"index": request["index"], "phase": phase,
                "wall_ms": (time.perf_counter() - start) * 1000,
                "success": False, "error": str(error)}
    elapsed = (time.perf_counter() - start) * 1000
    perf = response.get("performance", {})
    sample = {"index": request["index"], "phase": phase, "wall_ms": elapsed, "success": True,
              "timestamp_ns": response.get("timestamp_ns"), "payload_bytes": len(pixels or b""),
              "payload_sha256": hashlib.sha256(pixels).hexdigest() if pixels else None,
              "actual_view": response.get("view"), "stages_ms": perf.get("stages_ms", {}),
              "worker_total_ms": perf.get("worker_total_ms"),
              "tracking_epoch": response.get("tracking", {}).get("epoch")}
    for key in ("frame_cache_hit", "temporal_cache_hit", "segmentation_cache_hit", "cache_bytes"):
        if key in perf:
            sample[key] = perf[key]
    if "width" in response:
        sample["preview_size"] = [response["width"], response["height"]]
    if "pose" in response:
        pose = response["pose"]
        sample.update(pose_status=pose["status"], pose_valid=pose.get("pose_valid", False),
                      pose_processing_ms=pose["processing_ms"], position=pose["position"],
                      orientation_xyzw=pose["orientation_xyzw"], inliers=pose["inliers"])
    if "segmentation" in response:
        info = response["segmentation"]
        sample["segmentation"] = {key: info[key] for key in
            ("available", "processing_ms", "original_processing_ms", "provider", "threads", "error", "cache_hit") if key in info}
        if response.get("view") != "segmentation":
            sample.update(success=False, error=info.get("error", "Segmentation unavailable; RGB fallback"))
    return sample


def run_case(source, identity, settings, args, reference_core=None):
    case = {"input_id": identity["id"], "input_fingerprint": identity["fingerprint"],
            "settings": settings, "state": "ok", "samples": []}
    if settings["mode"] == "vo" and not identity["metadata"].get("vo_supported", True):
        case.update(state="skipped", reason=identity["metadata"].get("vo_unavailable_reason") or
                    "Source is not a supported calibrated temporal VO recording")
        return case
    if settings["view"] in {"pphumanseg", "deeplabv3_mobilenet"}:
        from studio_segmentation import valid_weights, model_path
        if not valid_weights(model_path(settings["view"]), settings["view"]):
            case.update(state="skipped", reason="Optional model weights are not installed; no downloads performed")
            return case
    for replay in range(args.passes):
        client = Client(args.transport, args.seed, args.opencv_threads)
        try:
            client.call(open_request(source, args.scenario))
            if settings["mode"] == "vo":
                if args.predecode_vo:
                    from studio_core import VisualOdometry
                    obj = client.engine.source
                    frames = [obj.frame(i)[0] for i in range(settings["effective_frames"])]
                    estimator = (reference_core.VisualOdometry if reference_core else VisualOdometry)(
                        settings["algorithm"], obj.k)
                    class PoseClient:
                        def call(self, request):
                            index = request["index"]
                            row, _ = estimator.step(frames[index], index, obj.time(index))
                            stamp = obj.timestamp_ns(index) if hasattr(obj, "timestamp_ns") else row["timestamp_ns"]
                            return {"pose": row, "timestamp_ns": int(stamp), "image_bytes": 0}, None
                    measured_client = PoseClient()
                else:
                    client.call({"op": "vo_start", "algorithm": settings["algorithm"]})
                    measured_client = client
            else:
                measured_client = client
            if settings["mode"] == "repeat":
                indices = [args.frame_index] * (1 + args.warmup + args.samples)
                phases = ["first"] + ["warmup"] * args.warmup + ["warm"] * args.samples
            else:
                indices = range(settings["effective_frames"])
                phases = ["first"] + ["warm"] * (settings["effective_frames"] - 1)
            for ordinal, (index, phase) in enumerate(zip(indices, phases)):
                request = {"op": "vo_step" if settings["mode"] == "vo" else "frame", "index": index,
                           "view": "rgb" if settings["view"] == "rgb" else "segmentation",
                           "segmentation_model": settings["view"], "overlays": settings["overlays"],
                           "image": settings["image"], "preview_width": settings["preview_width"]}
                sample = measure(measured_client, request, phase)
                sample["replay"] = replay
                sample["ordinal"] = ordinal
                case["samples"].append(sample)
                if not sample["success"] and "stages_ms" not in sample:
                    break  # A missing VO frame invalidates the rest of this replay.
        except Exception as error:
            case.update(state="error", reason=str(error))
        finally:
            client.close()
    case["summary"] = summarize(case["samples"])
    if settings["mode"] != "repeat":
        timestamps = [s["timestamp_ns"] for s in case["samples"] if s.get("replay") == 0 and "timestamp_ns" in s]
        if len(timestamps) > 1:
            case["summary"]["ordered_span_ms"] = (timestamps[-1] - timestamps[0]) / 1e6
    if case["summary"]["failure_count"]:
        case["state"] = "error"
    return case


def reference_core(revision):
    """Read a trusted repository revision without checkout or worktree mutation."""
    source = subprocess.check_output(["git", "show", f"{revision}:python/studio_core.py"], cwd=ROOT)
    with tempfile.TemporaryDirectory(prefix="vision-benchmark-core-") as folder:
        path = Path(folder) / "reference_core.py"
        path.write_bytes(source)
        spec = importlib.util.spec_from_file_location("benchmark_reference_core", path)
        module = importlib.util.module_from_spec(spec)
        previous = sys.modules.get(spec.name)
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            if previous is None:
                del sys.modules[spec.name]
            else:
                sys.modules[spec.name] = previous
    return module, hashlib.sha256(source).hexdigest()


def compare_reports(baseline, current):
    result = {"boundary": current["measurement_boundary"], "cases": []}
    host_matches = baseline["environment"] == current["environment"] and \
        baseline["measurement_boundary"] == current["measurement_boundary"]
    for after in current["cases"]:
        candidates = [b for b in baseline["cases"] if b["input_id"] == after["input_id"] and b["settings"] == after["settings"]]
        item = {"input_id": after["input_id"], "settings": after["settings"], "comparable": False}
        result["cases"].append(item)
        if len(candidates) != 1:
            item["reason"] = "No unique baseline with identical workload settings"
            continue
        before = candidates[0]
        if not host_matches or before["input_fingerprint"] != after["input_fingerprint"]:
            item["reason"] = "Measurement boundary, environment or input fingerprint differs"
            continue
        if any(c["state"] != "ok" or c.get("summary", {}).get("failure_count", 0) for c in (before, after)):
            item["reason"] = "One run failed or was skipped"
            continue
        if baseline.get("source_changed_during_measurement") or current.get("source_changed_during_measurement"):
            item["reason"] = "Source files changed during a measurement"
            continue
        a, b = before["summary"]["warm"]["p50_ms"], after["summary"]["warm"]["p50_ms"]
        if a is None or b is None or b == 0:
            item["reason"] = "Missing warm samples"
            continue
        item.update(comparable=True, baseline_p50_ms=a, current_p50_ms=b, p50_speedup=a/b)
        old_samples = {(s["replay"], s["ordinal"], s["phase"], s["index"]): s for s in before["samples"]}
        pairs = [(old_samples.get((s["replay"], s["ordinal"], s["phase"], s["index"])), s) for s in after["samples"]]
        item["payloads_equal"] = len(before["samples"]) == len(after["samples"]) and all(
            old is not None and old.get("payload_sha256") == new.get("payload_sha256") for old, new in pairs)
        poses = [(old, new) for old, new in pairs if old and "position" in old and "position" in new]
        if poses:
            item["max_abs_position_difference"] = max(abs(a-b) for old,new in poses for a,b in zip(old["position"],new["position"]))
            item["max_abs_quaternion_difference"] = max(abs(a-b) for old,new in poses for a,b in zip(old["orientation_xyzw"],new["orientation_xyzw"]))
            item["pose_statuses_equal"] = all(old["pose_status"] == new["pose_status"] for old,new in poses)
        if not item["payloads_equal"] or item.get("max_abs_position_difference", 0) > 1e-9 or \
                item.get("max_abs_quaternion_difference", 0) > 1e-9 or not item.get("pose_statuses_equal", True):
            item.update(comparable=False, reason="Outputs differ; an accuracy/quality review is required")
            del item["p50_speedup"]
    return result


def environment():
    def version(package):
        try:
            return importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            return None
    cpu = platform.processor()
    if sys.platform == "darwin":
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    return {"platform": platform.platform(), "machine": platform.machine(), "cpu": cpu,
            "python": platform.python_version(), "opencv": cv2.__version__,
            "opencv_threads": cv2.getNumThreads(), "numpy": version("numpy"),
            "torch": version("torch"), "torchvision": version("torchvision")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", help="Repeat for multiple sources; default: demo")
    parser.add_argument("--scenario", choices=["drive", "lead_departure", "rear_approach"], default="drive")
    parser.add_argument("--modes", nargs="+", choices=["repeat", "sequence", "vo"], default=["repeat", "sequence", "vo"])
    parser.add_argument("--views", nargs="+", choices=VIEWS, default=["rgb"])
    parser.add_argument("--algorithms", nargs="+", choices=["orb_vo", "klt_vo"], default=["orb_vo", "klt_vo"])
    parser.add_argument("--frames", type=int, default=30, help="Ordered frames, clamped to source count; never wraps")
    parser.add_argument("--samples", type=int, default=8, help="Warm repeated-frame samples per replay")
    parser.add_argument("--warmup", type=int, default=0, help="Discarded repeated-frame calls after first load")
    parser.add_argument("--passes", type=int, default=1, help="Independent ordered runs / model instances")
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--preview-width", type=int, default=960)
    parser.add_argument("--no-overlays", action="store_true")
    parser.add_argument("--vo-image", action="store_true", help="Include RGB preview in ordered VO timing")
    parser.add_argument("--predecode-vo", action="store_true", help="Time only VO.step using identical predecoded frames")
    parser.add_argument("--core-ref", help="Trusted Git revision of studio_core.py for --predecode-vo; read-only")
    parser.add_argument("--transport", choices=["engine", "pipe"], default="engine")
    parser.add_argument("--opencv-threads", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--label", default="measurement")
    parser.add_argument("--baseline", type=Path, help="Attach comparison with a previous CLI report")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if min(args.frames, args.samples, args.passes) < 1 or min(args.frame_index, args.warmup) < 0:
        parser.error("Frames, samples and passes must be positive; index and warmup must be nonnegative")
    if not 320 <= args.preview_width <= 1920 or (args.opencv_threads is not None and args.opencv_threads < 1):
        parser.error("Preview width must be 320..1920; OpenCV threads must be positive")
    if args.core_ref and not args.predecode_vo:
        parser.error("--core-ref requires --predecode-vo")
    if args.predecode_vo and (args.modes != ["vo"] or args.transport != "engine" or args.vo_image):
        parser.error("--predecode-vo requires --modes vo, engine transport and no --vo-image")
    if args.opencv_threads is not None:
        cv2.setNumThreads(args.opencv_threads)
    def source_hashes():
        return {p.name: digest(p) for p in sorted((ROOT/"python").glob("studio_*.py"))}
    hashes = source_hashes()
    core, core_hash = reference_core(args.core_ref) if args.core_ref else (None, hashes["studio_core.py"])
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT))
    from studio_segmentation import MODEL_SPECS
    report = {"schema_version": 1, "checked_at": datetime.now(timezone.utc).isoformat(), "label": args.label,
              "measurement_boundary": "VisualOdometry.step wall time; predecoded frames; excludes source, tracking/ADAS, IPC and rendering" if args.predecode_vo else
                  "Engine.handle wall time; excludes JSON serialization, IPC and rendering" if args.transport == "engine"
                  else "Worker request/response wall time including JSON and pipe transport; excludes process startup and rendering",
              "environment": environment(), "revision": revision, "working_tree_dirty": dirty,
              "source_hashes": hashes, "benchmark_sha256": digest(__file__),
              "core_implementation": {"ref": args.core_ref or "working_tree", "sha256": core_hash},
              "models": {name: {key: MODEL_SPECS[name][key] for key in ("bytes", "sha256")}
                         for name in args.views if name in MODEL_SPECS}, "inputs": [], "cases": []}
    for source in args.input or ["demo"]:
        identity = source_identity(source, args.scenario, args.frames, args.frame_index)
        if args.frame_index >= identity["metadata"]["count"]:
            parser.error("Repeated frame index is outside source")
        report["inputs"].append(identity)
        for mode in args.modes:
            for view in (["rgb"] if mode == "vo" else args.views):
                for algorithm in (args.algorithms if mode == "vo" else [None]):
                    cv2.setRNGSeed(args.seed)
                    settings = {"mode": mode, "view": view, "algorithm": algorithm,
                                "effective_frames": min(args.frames, identity["metadata"]["count"]),
                                "samples": args.samples, "warmup": args.warmup, "passes": args.passes,
                                "frame_index": args.frame_index, "overlays": not args.no_overlays,
                                "image": mode != "vo" or args.vo_image, "preview_width": args.preview_width,
                                "transport": args.transport, "seed": args.seed, "predecoded_vo": args.predecode_vo}
                    case = run_case(source, identity, settings, args, core)
                    report["cases"].append(case)
                    print(f"{identity['id']} {mode} {algorithm or view}: {case['state']} "
                          f"{case.get('summary', {}).get('warm', {})}", file=sys.stderr, flush=True)
    report["source_changed_during_measurement"] = hashes != source_hashes()
    if args.baseline:
        report["comparison"] = compare_reports(json.loads(args.baseline.read_text()), report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(str(args.output))
    return int(any(case["state"] == "error" for case in report["cases"]) or report["source_changed_during_measurement"])


if __name__ == "__main__":
    raise SystemExit(main())
