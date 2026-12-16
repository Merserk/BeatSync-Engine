"""Regression tests for near-CFR single-pass analysis routing."""

import os
import sys
import unittest

from pathlib import Path
from unittest.mock import patch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from ffmpeg_runtime import MediaError
from frame_timing import FrameTimingResult
from gpu_video import GPUVideoPath, decoded_analysis_frames

from contextlib import contextmanager
from unittest.mock import MagicMock

from tempfile import TemporaryDirectory

from video_analysis import (
    _video_signature,
    _cache_path,
    _load_cache,
    _save_cache,
    ANALYSIS_VERSION,
    _analyze_single_video,
)


class DecoderReached(Exception):
    """Sentinel indicating that the eligibility gate was passed."""


class NearCFRRoutingTests(unittest.TestCase):

    def setUp(self):
        self.video_file = "test.mp4"

        self.route = GPUVideoPath(
            backend="cuda",
            hardware_decode=True,
            device_index=0,
        )

        self.stream = {
            "avg_frame_rate": "324000000/2699993",
            "r_frame_rate": "120/1",
            "color_space": "bt709",
        }

        self.timing = FrameTimingResult(
            eligible=True,
            reason="Near-CFR timestamp validation passed",
            frame_count=3600,
            fps=120.00031111,
            max_drift_frames=0.105857,
            max_interval_error_frames=0.155998,
        )

        self.mock_fps = self.start_patch(
            "gpu_video.video_fps",
            return_value=120.00031111,
        )

        self.mock_stream = self.start_patch(
            "gpu_video.video_stream",
            return_value=self.stream,
        )

        self.mock_inspection = self.start_patch(
            "gpu_video.inspect_near_cfr",
            return_value=self.timing,
        )

        # Resolution lookup occurs after the eligibility gate.
        # Stop here rather than launching a real decoder.
        self.mock_resolution = self.start_patch(
            "gpu_video.video_resolution",
            side_effect=DecoderReached,
        )

        self.mock_popen = self.start_patch(
            "gpu_video.subprocess.Popen",
            side_effect=AssertionError(
                "Integration test attempted real decoding"
            ),
        )

        self.mock_spool = self.start_patch(
            "gpu_video.tempfile.SpooledTemporaryFile",
            side_effect=AssertionError(
                "Integration test attempted spool allocation"
            ),
        )

    def start_patch(self, target, **kwargs):
        patcher = patch(target, **kwargs)

        mock = patcher.start()
        self.addCleanup(patcher.stop)

        return mock

    def enter_decoder(self):
        with decoded_analysis_frames(
            self.video_file,
            route=self.route,
        ):
            self.fail("Unexpected decoder completion")

    def assert_decoder_reached(self):
        with self.assertRaises(DecoderReached):
            self.enter_decoder()

        self.mock_resolution.assert_called_once_with(
            self.video_file
        )

    def assert_decoder_not_reached(self):
        self.mock_resolution.assert_not_called()
        self.mock_popen.assert_not_called()
        self.mock_spool.assert_not_called()

    def test_default_preserves_existing_vfr_rejection(self):
        with patch.dict(os.environ):
            os.environ.pop("BEATSYNC_NEAR_CFR", None)

            with self.assertRaisesRegex(
                MediaError,
                "Variable frame rate",
            ):
                self.enter_decoder()

        self.mock_inspection.assert_not_called()
        self.assert_decoder_not_reached()

    def test_explicitly_disabled_near_cfr(self):
        with patch.dict(
            os.environ,
            {"BEATSYNC_NEAR_CFR": "0"},
        ):
            with self.assertRaisesRegex(
                MediaError,
                "Variable frame rate",
            ):
                self.enter_decoder()

        self.mock_inspection.assert_not_called()
        self.assert_decoder_not_reached()

    def test_enabled_eligible_source(self):
        with patch.dict(
            os.environ,
            {"BEATSYNC_NEAR_CFR": "1"},
        ):
            self.assert_decoder_reached()

        self.mock_inspection.assert_called_once_with(
            self.video_file
        )

    def test_enabled_ineligible_source(self):
        self.mock_inspection.return_value = FrameTimingResult(
            False,
            "Excessive cumulative timestamp drift",
        )

        with patch.dict(
            os.environ,
            {"BEATSYNC_NEAR_CFR": "1"},
        ):
            with self.assertRaisesRegex(
                MediaError,
                "Near-CFR validation rejected source",
            ):
                self.enter_decoder()

        self.mock_inspection.assert_called_once_with(
            self.video_file
        )

        self.assert_decoder_not_reached()

    def test_packet_inspection_failure(self):
        self.mock_inspection.return_value = FrameTimingResult(
            False,
            "Timestamp inspection failed: FFprobe timed out",
        )

        with patch.dict(
            os.environ,
            {"BEATSYNC_NEAR_CFR": "1"},
        ):
            with self.assertRaisesRegex(
                MediaError,
                "FFprobe timed out",
            ):
                self.enter_decoder()

        self.mock_inspection.assert_called_once_with(
            self.video_file
        )

        self.assert_decoder_not_reached()

    def test_cfr_source_with_optimisation_disabled(self):
        self.stream["avg_frame_rate"] = "120/1"

        with patch.dict(
            os.environ,
            {"BEATSYNC_NEAR_CFR": "0"},
        ):
            self.assert_decoder_reached()

        self.mock_inspection.assert_not_called()

    def test_cfr_source_with_optimisation_enabled(self):
        self.stream["avg_frame_rate"] = "120/1"

        with patch.dict(
            os.environ,
            {"BEATSYNC_NEAR_CFR": "1"},
        ):
            self.assert_decoder_reached()

        self.mock_inspection.assert_not_called()

    def test_unrecognised_environment_value(self):
        with patch.dict(
            os.environ,
            {"BEATSYNC_NEAR_CFR": "invalid"},
        ):
            with self.assertRaisesRegex(
                MediaError,
                "Variable frame rate",
            ):
                self.enter_decoder()

        self.mock_inspection.assert_not_called()
        self.assert_decoder_not_reached()

    def test_existing_colour_space_restriction_preserved(self):
        self.stream["color_space"] = "bt2020c"

        with patch.dict(
            os.environ,
            {"BEATSYNC_NEAR_CFR": "1"},
        ):
            with self.assertRaisesRegex(
                MediaError,
                "Constant-luminance BT.2020",
            ):
                self.enter_decoder()

        self.mock_inspection.assert_not_called()
        self.assert_decoder_not_reached()

    def test_unavailable_gpu_route(self):
        with patch(
            "gpu_video.get_gpu_video_path",
            return_value=None,
        ):
            with self.assertRaisesRegex(
                MediaError,
                "No working GPU video route",
            ):
                with decoded_analysis_frames(self.video_file):
                    self.fail("Unexpected decoder completion")

        self.mock_inspection.assert_not_called()
        self.assert_decoder_not_reached()


class AnalysisFallbackTests(unittest.TestCase):

    def setUp(self):
        self.video_file = "test.mp4"

        self.scene_changes = [5.0, 15.0]

        self.windows = [
            (0.0, 5.0),
            (5.0, 10.0),
        ]

        self.metrics = [
            {"metrics_backend": "Taichi Vulkan"},
            {"metrics_backend": "Taichi Vulkan"},
        ]

        self.candidates = [
            {"id": "candidate_1", "editorial_score": 0.8},
            {"id": "candidate_2", "editorial_score": 0.6},
        ]

        self.capture = MagicMock()
        self.capture.isOpened.return_value = True

        self.frame_cache = MagicMock()
        self.frame_cache.backend = "CUDA decode + resize"
        self.frame_cache.count = 180
        self.frame_cache.analysis_fps = 6.0
        self.frame_cache.scene_changes = self.scene_changes
        self.frame_cache.color_conversion_backend = "Taichi Vulkan"

        self.start_patch(
            "get_video_duration",
            return_value=30.0,
        )

        self.start_patch(
            "get_video_fps",
            return_value=120.0,
        )

        self.start_patch(
            "get_video_resolution",
            return_value=(1920, 1080),
        )

        self.start_patch(
            "_use_gpu_scene_detection",
            side_effect=lambda use_gpu: use_gpu,
        )

        self.start_patch(
            "_use_gpu_candidate_metrics",
            side_effect=lambda use_gpu: use_gpu,
        )

        self.start_patch(
            "_build_boundaries",
            return_value=[0.0, 5.0, 15.0, 30.0],
        )

        self.start_patch(
            "_make_candidate_windows",
            return_value=self.windows,
        )

        self.mock_scene_detection = self.start_patch(
            "detect_video_scene_changes",
            return_value=self.scene_changes,
        )

        self.mock_capture = self.start_patch(
            "_open_video_capture",
            return_value=self.capture,
        )

        self.mock_direct_metrics = self.start_patch(
            "_measure_windows",
            return_value=self.metrics,
        )

        self.mock_cached_metrics = self.start_patch(
            "_measure_cached_windows",
            return_value=self.metrics,
        )

        self.mock_build_candidate = self.start_patch(
            "_build_candidate",
            side_effect=self.candidates,
        )

        self.mock_qwen = self.start_patch(
            "_annotate_candidates_with_qwen",
        )

        self.mock_decoder = self.start_patch(
            "decoded_analysis_frames",
            side_effect=self.successful_decoder,
        )

    def start_patch(self, name, **kwargs):
        patcher = patch(
            f"video_analysis.{name}",
            **kwargs,
        )

        mock = patcher.start()
        self.addCleanup(patcher.stop)

        return mock

    @contextmanager
    def successful_decoder(self, video_file):
        yield self.frame_cache

    def analyse(self, use_gpu=True, single_pass="1"):
        with patch.dict(
            os.environ,
            {
                "BEATSYNC_GPU_SINGLE_PASS": single_pass,
                "BEATSYNC_NEAR_CFR": "1",
            },
        ):
            return _analyze_single_video(
                video_file=self.video_file,
                use_gpu=use_gpu,
                enable_ai=False,
                qwen_model_path="",
                audio_profile={},
                defer_ai=True,
            )

    def assert_usable_result(self, result):
        self.assertEqual(result["candidate_count"], 2)
        self.assertEqual(result["candidates"], self.candidates)
        self.assertEqual(result["scene_changes"], self.scene_changes)
        self.assertEqual(result["duration"], 30.0)

        self.assertEqual(
            self.mock_build_candidate.call_count,
            2,
        )

        self.mock_qwen.assert_not_called()

    def assert_direct_analysis(self, result):
        self.assert_usable_result(result)

        self.mock_scene_detection.assert_called_once()
        self.mock_capture.assert_called_once_with(
            self.video_file
        )

        self.mock_direct_metrics.assert_called_once()
        self.capture.release.assert_called_once()

        self.assertIn(
            "scene_detection_seconds",
            result["timings"],
        )

        self.assertIn(
            "candidate_scoring_seconds",
            result["timings"],
        )

    def test_successful_single_pass(self):
        result = self.analyse()

        self.assert_usable_result(result)

        self.mock_decoder.assert_called_once_with(
            self.video_file
        )

        self.mock_cached_metrics.assert_called_once()

        self.mock_scene_detection.assert_not_called()
        self.mock_direct_metrics.assert_not_called()
        self.mock_capture.assert_not_called()

        self.assertEqual(
            result["timings"]["analysis_decode_backend"],
            "CUDA decode + resize",
        )

        self.assertNotIn(
            "gpu_single_pass_error",
            result["timings"],
        )

    def test_rejected_near_cfr_falls_back(self):
        self.mock_decoder.side_effect = MediaError(
            "Near-CFR validation rejected source: "
            "Excessive cumulative timestamp drift"
        )

        result = self.analyse()

        self.assert_direct_analysis(result)

        self.mock_decoder.assert_called_once()
        self.mock_cached_metrics.assert_not_called()

        self.assertIn(
            "Near-CFR validation rejected source",
            result["timings"]["gpu_single_pass_error"],
        )

    def test_disabled_near_cfr_falls_back(self):
        self.mock_decoder.side_effect = MediaError(
            "Variable frame rate requires the direct "
            "timestamp-aware source path"
        )

        result = self.analyse()

        self.assert_direct_analysis(result)
        self.mock_cached_metrics.assert_not_called()

        self.assertIn(
            "Variable frame rate",
            result["timings"]["gpu_single_pass_error"],
        )

    def test_packet_probe_failure_falls_back(self):
        self.mock_decoder.side_effect = MediaError(
            "Near-CFR validation rejected source: "
            "Timestamp inspection failed: FFprobe timed out"
        )

        result = self.analyse()

        self.assert_direct_analysis(result)
        self.mock_cached_metrics.assert_not_called()

        self.assertIn(
            "FFprobe timed out",
            result["timings"]["gpu_single_pass_error"],
        )

    def test_decoder_failure_falls_back(self):
        self.mock_decoder.side_effect = MediaError(
            "GPU analysis produced an incomplete raw frame"
        )

        result = self.analyse()

        self.assert_direct_analysis(result)
        self.mock_cached_metrics.assert_not_called()

        self.assertIn(
            "incomplete raw frame",
            result["timings"]["gpu_single_pass_error"],
        )

    def test_cached_scoring_failure_falls_back(self):
        self.mock_cached_metrics.side_effect = RuntimeError(
            "Cached candidate scoring failed"
        )

        result = self.analyse()

        self.assert_direct_analysis(result)
        self.mock_cached_metrics.assert_called_once()

        self.assertIn(
            "Cached candidate scoring failed",
            result["timings"]["gpu_single_pass_error"],
        )

        for key in (
            "analysis_decode_backend",
            "gpu_analysis_sample_frames",
            "gpu_analysis_sample_fps",
            "color_conversion_backend",
            "frame_sampling_backend",
            "gpu_scored_windows",
            "candidate_metrics_backend",
        ):
            with self.subTest(key=key):
                self.assertNotIn(key, result["timings"])

    def test_single_pass_explicitly_disabled(self):
        result = self.analyse(single_pass="0")

        self.assert_direct_analysis(result)

        self.mock_decoder.assert_not_called()
        self.mock_cached_metrics.assert_not_called()

        self.assertNotIn(
            "gpu_single_pass_error",
            result["timings"],
        )

    def test_cpu_analysis_bypasses_single_pass(self):
        result = self.analyse(use_gpu=False)

        self.assert_direct_analysis(result)

        self.mock_decoder.assert_not_called()
        self.mock_cached_metrics.assert_not_called()

        self.assertFalse(
            self.mock_scene_detection.call_args.kwargs["use_gpu"]
        )

        self.assertFalse(
            self.mock_direct_metrics.call_args.kwargs["use_gpu"]
        )

    def test_decoder_cleanup_failure_falls_back(self):

        @contextmanager
        def failing_cleanup(video_file):
            yield self.frame_cache

            raise MediaError("Decoder cleanup failed")

        self.mock_decoder.side_effect = failing_cleanup

        result = self.analyse()

        self.assert_direct_analysis(result)
        self.mock_cached_metrics.assert_called_once()

        self.assertIn(
            "Decoder cleanup failed",
            result["timings"]["gpu_single_pass_error"],
        )

        self.assertNotIn(
            "analysis_decode_backend",
            result["timings"],
        )

        self.assertNotIn(
            "gpu_analysis_sample_frames",
            result["timings"],
        )


class NearCFRCacheCompatibilityTests(unittest.TestCase):

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)

        self.root = Path(temporary.name)

        self.video_file = str(self.root / "source.mp4")
        Path(self.video_file).write_bytes(b"test source footage")

        self.cache_dir = self.root / "cache"

        cache_patch = patch(
            "video_analysis.VIDEO_ANALYSIS_CACHE_DIR",
            str(self.cache_dir),
        )
        cache_patch.start()
        self.addCleanup(cache_patch.stop)

        model_patch = patch(
            "video_analysis._qwen_backend_signature_token",
            return_value="test_model_identity",
        )
        model_patch.start()
        self.addCleanup(model_patch.stop)

        budget_patch = patch(
            "video_analysis._qwen_max_windows",
            return_value=120,
        )
        budget_patch.start()
        self.addCleanup(budget_patch.stop)

    def optimisation_settings(self, enabled):
        return patch.dict(
            os.environ,
            {
                "BEATSYNC_NEAR_CFR": "1" if enabled else "0",
                "BEATSYNC_GPU_SINGLE_PASS": "1" if enabled else "0",
            },
        )

    def signature(self, enabled, enable_ai):
        with self.optimisation_settings(enabled):
            return _video_signature(
                self.video_file,
                enable_ai,
                None,
            )

    def assert_cache_survives_toggle(self, enable_ai):
        data = {
            "analysis_version": ANALYSIS_VERSION,
            "ai_enabled": enable_ai,
            "ai_complete": enable_ai,
            "candidate_count": 1,
            "candidates": [
                {
                    "id": "test_candidate",
                    "editorial_score": 0.8,
                }
            ],
            "timings": {
                "qwen_tag_count": 1 if enable_ai else 0,
            },
        }

        for initial_state in (False, True):
            with self.subTest(initial_state=initial_state):

                with self.optimisation_settings(initial_state):
                    original_path = _cache_path(
                        self.video_file,
                        enable_ai,
                        None,
                    )

                    _save_cache(original_path, data)

                with self.optimisation_settings(not initial_state):
                    toggled_path = _cache_path(
                        self.video_file,
                        enable_ai,
                        None,
                    )

                    self.assertEqual(
                        original_path,
                        toggled_path,
                    )

                    loaded = _load_cache(
                        toggled_path,
                        require_ai=enable_ai,
                    )

                    self.assertEqual(loaded, data)

    def test_visual_signature_independent_of_optimisation(self):
        self.assertEqual(
            self.signature(False, False),
            self.signature(True, False),
        )

    def test_semantic_signature_independent_of_optimisation(self):
        self.assertEqual(
            self.signature(False, True),
            self.signature(True, True),
        )

    def test_visual_cache_survives_optimisation_toggle(self):
        self.assert_cache_survives_toggle(enable_ai=False)

    def test_semantic_cache_survives_optimisation_toggle(self):
        self.assert_cache_survives_toggle(enable_ai=True)


if __name__ == "__main__":
    unittest.main()