import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from benchmark import Client, compare_reports, main, measure, stats


class BenchmarkTests(unittest.TestCase):
    def test_empty_samples_and_interpolated_tail(self):
        self.assertIsNone(stats([])["p95_ms"])
        self.assertAlmostEqual(stats([1, 2, 3, 4])["p95_ms"], 3.85)
        with self.assertRaises(ValueError):
            stats([float("nan")])

    def test_sequence_clamps_to_available_frames_and_hashes_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "recording"
            folder.mkdir()
            for i in range(3):
                cv2.imwrite(str(folder / f"{i}.png"), np.full((48, 64, 3), i * 50, np.uint8))
            output = Path(temporary) / "report.json"
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                result = main(["--input", str(folder), "--frames", "50", "--modes", "sequence",
                               "--output", str(output)])
            report = json.loads(output.read_text())
            self.assertEqual(result, 0)
            case = report["cases"][0]
            self.assertEqual([s["index"] for s in case["samples"]], [0, 1, 2])
            self.assertEqual(case["summary"]["first"]["count"], 1)
            self.assertEqual(case["summary"]["warm"]["count"], 2)
            self.assertEqual(case["summary"]["failure_count"], 0)
            self.assertEqual(case["summary"]["payload_bytes"], [48 * 64 * 4])
            self.assertEqual(len(report["inputs"][0]["files"]), 3)
            self.assertEqual(len(report["inputs"][0]["fingerprint"]), 64)

    def test_pipe_and_engine_measure_same_pixels_and_boundaries(self):
        samples = []
        for transport in ("engine", "pipe"):
            client = Client(transport)
            try:
                client.call({"op": "demo"})
                samples.append(measure(client, {"op": "frame", "index": 0}, "first"))
            finally:
                client.close()
        self.assertTrue(all(s["success"] for s in samples))
        self.assertEqual(samples[0]["payload_sha256"], samples[1]["payload_sha256"])
        self.assertEqual(samples[0]["preview_size"], [960, 540])
        self.assertTrue(all(s["wall_ms"] >= s["worker_total_ms"] for s in samples))

    def test_rgb_fallback_is_not_counted_as_successful_segmentation(self):
        class MissingModel:
            def call(self, request):
                return {"view": "rgb", "segmentation": {"available": False,
                        "error": "weights missing"}}, b""
        sample = measure(MissingModel(), {"index": 0}, "first")
        self.assertFalse(sample["success"])
        self.assertEqual(sample["error"], "weights missing")

    def test_git_reference_predecoded_vo_preserves_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            before = Path(temporary) / "before.json"
            after = Path(temporary) / "after.json"
            args = ["--input", "demo", "--frames", "3", "--modes", "vo",
                    "--algorithms", "orb_vo", "--predecode-vo"]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(args + ["--core-ref", "HEAD", "--output", str(before)]), 0)
                self.assertEqual(main(args + ["--baseline", str(before), "--output", str(after)]), 0)
            report = json.loads(after.read_text())
            comparison = report["comparison"]["cases"][0]
            self.assertTrue(comparison["comparable"])
            self.assertEqual(comparison["max_abs_position_difference"], 0)
            self.assertEqual(comparison["max_abs_quaternion_difference"], 0)
            self.assertTrue(comparison["pose_statuses_equal"])
            self.assertEqual(report["cases"][0]["summary"]["payload_bytes"], [0])

    def test_comparison_rejects_environment_data_and_quality_changes(self):
        case = {"input_id": "demo", "input_fingerprint": "data-a", "settings": {"mode": "repeat"},
                "state": "ok", "summary": {"failure_count": 0, "warm": {"p50_ms": 10}},
                "samples": [{"index": 0, "phase": "warm", "replay": 0, "ordinal": 0,
                             "payload_sha256": "pixels-a"}]}
        before = {"measurement_boundary": "engine", "environment": {"cpu": "one"}, "cases": [case]}
        after = copy.deepcopy(before)
        after["cases"][0]["summary"]["warm"]["p50_ms"] = 5
        comparison = compare_reports(before, after)["cases"][0]
        self.assertTrue(comparison["comparable"])
        self.assertEqual(comparison["p50_speedup"], 2)
        for mutate in (
            lambda r: r["environment"].update(cpu="two"),
            lambda r: r["cases"][0].update(input_fingerprint="data-b"),
            lambda r: r["cases"][0]["samples"][0].update(payload_sha256="pixels-b"),
            lambda r: r.update(source_changed_during_measurement=True),
        ):
            changed = copy.deepcopy(after)
            mutate(changed)
            comparison = compare_reports(before, changed)["cases"][0]
            self.assertFalse(comparison["comparable"])
            self.assertNotIn("p50_speedup", comparison)


if __name__ == "__main__":
    unittest.main()
