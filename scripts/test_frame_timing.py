"""Regression tests for conservative near-CFR classification."""

import json
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from fractions import Fraction

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ffmpeg_runtime import MediaError
from frame_timing import (
    validate_frame_timestamps,
    validate_near_cfr_metadata,
    inspect_near_cfr,
    validate_frame_ticks,
    validate_packet_structure,
)


def uniform_timestamps(fps=120.0, count=3600):
    return [index / fps for index in range(count)]


def valid_stream():
    return {
        "index": 0,
        "codec_type": "video",
        "codec_name": "h264",
        "r_frame_rate": "120/1",
        "avg_frame_rate": "120/1",
        "nb_frames": "3600",
        "start_time": "0.000000",
        "start_pts": 0,
        "time_base": "1/90000",
        "duration_ts": 2700000,
        "field_order": "progressive",
        "disposition": {
            "attached_pic": 0,
        },
    }


def valid_container():
    return {
        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
    }


class TimestampValidationTests(unittest.TestCase):

    def test_exact_cfr(self):
        for fps in (24, 30, 60, 120, 240):
            with self.subTest(fps=fps):
                result = validate_frame_timestamps(
                    uniform_timestamps(fps),
                    fps,
                    3600,
                )
                self.assertTrue(result.eligible)

    def test_fractional_frame_rates(self):
        for fps in (24000 / 1001, 30000 / 1001, 60000 / 1001):
            with self.subTest(fps=fps):
                result = validate_frame_timestamps(
                    uniform_timestamps(fps),
                    fps,
                    3600,
                )
                self.assertTrue(result.eligible)

    def test_small_timestamp_jitter(self):
        fps = 120.0
        timestamps = uniform_timestamps(fps)

        for index in range(1, len(timestamps)):
            timestamps[index] += (
                math.sin(index) * 0.08 / fps
            )

        result = validate_frame_timestamps(
            timestamps, fps, 3600
        )

        self.assertTrue(result.eligible)

    def test_reordered_packets(self):
        timestamps = uniform_timestamps()

        for index in range(1, len(timestamps) - 1, 2):
            timestamps[index], timestamps[index + 1] = (
                timestamps[index + 1],
                timestamps[index],
            )

        result = validate_frame_timestamps(
            timestamps, 120, 3600
        )

        self.assertTrue(result.eligible)

    def test_excessive_cumulative_drift(self):
        timestamps = [
            index * 1.0001 / 120
            for index in range(3600)
        ]

        result = validate_frame_timestamps(
            timestamps, 120, 3600
        )

        self.assertFalse(result.eligible)
        self.assertIn("drift", result.reason.lower())

    def test_excessive_interval_variation(self):
        timestamps = uniform_timestamps()

        for index in range(1, len(timestamps)):
            direction = 1 if index % 2 else -1
            timestamps[index] += direction * 0.2 / 120

        result = validate_frame_timestamps(
            timestamps, 120, 3600
        )

        self.assertFalse(result.eligible)
        self.assertIn("interval", result.reason.lower())

    def test_irregular_vfr_with_correct_average(self):
        timestamps = [0.0]

        for index in range(1, 3601):
            interval = (
                0.5 / 120 if index % 2
                else 1.5 / 120
            )

            timestamps.append(timestamps[-1] + interval)

        result = validate_frame_timestamps(
            timestamps, 120, 3601
        )

        self.assertFalse(result.eligible)

    def test_missing_frame(self):
        timestamps = uniform_timestamps()
        del timestamps[100]

        result = validate_frame_timestamps(
            timestamps, 120, 3600
        )

        self.assertFalse(result.eligible)

    def test_duplicate_timestamp(self):
        timestamps = uniform_timestamps()
        timestamps[100] = timestamps[99]

        result = validate_frame_timestamps(
            timestamps, 120, 3600
        )

        self.assertFalse(result.eligible)
        self.assertIn("duplicate", result.reason.lower())

    def test_missing_timestamp(self):
        timestamps = uniform_timestamps()
        timestamps[100] = None

        self.assertFalse(
            validate_frame_timestamps(
                timestamps, 120, 3600
            ).eligible
        )

    def test_nonfinite_timestamps(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                timestamps = uniform_timestamps()
                timestamps[100] = value

                self.assertFalse(
                    validate_frame_timestamps(
                        timestamps, 120, 3600
                    ).eligible
                )

    def test_nonzero_start(self):
        for offset in (-1.0, 0.1, 10.0):
            with self.subTest(offset=offset):
                timestamps = [
                    value + offset
                    for value in uniform_timestamps()
                ]

                self.assertFalse(
                    validate_frame_timestamps(
                        timestamps, 120, 3600
                    ).eligible
                )

    def test_invalid_fps(self):
        for fps in (0, -120, float("nan"), float("inf")):
            with self.subTest(fps=fps):
                self.assertFalse(
                    validate_frame_timestamps(
                        [0.0, 0.01], fps, 2
                    ).eligible
                )

    def test_insufficient_frames(self):
        for timestamps in ([], [0.0]):
            with self.subTest(timestamps=timestamps):
                self.assertFalse(
                    validate_frame_timestamps(
                        timestamps, 120, len(timestamps)
                    ).eligible
                )

    def test_just_inside_drift_threshold(self):
        timestamps = uniform_timestamps()
        timestamps[-1] += 0.249 / 120

        self.assertTrue(
            validate_frame_timestamps(
                timestamps, 120, 3600
            ).eligible
        )

    def test_just_outside_drift_threshold(self):
        timestamps = uniform_timestamps()
        timestamps[-1] += 0.251 / 120

        self.assertFalse(
            validate_frame_timestamps(
                timestamps, 120, 3600
            ).eligible
        )


class IntegerTimestampValidationTests(unittest.TestCase):

    TIME_BASE = Fraction(1, 90000)
    FPS = Fraction(120, 1)
    COUNT = 3600
    TICKS_PER_FRAME = 750

    def timestamps(self):
        return [
            index * self.TICKS_PER_FRAME
            for index in range(self.COUNT)
        ]

    def validate(self, timestamps, fps=None, time_base=None):
        return validate_frame_ticks(
            timestamps,
            self.TIME_BASE if time_base is None else time_base,
            self.FPS if fps is None else fps,
            self.COUNT,
        )

    def test_exact_integer_grid(self):
        result = self.validate(self.timestamps())

        self.assertTrue(result.eligible)
        self.assertEqual(result.max_drift_frames, 0)
        self.assertEqual(result.max_interval_error_frames, 0)

    def test_fractional_frame_rate(self):
        fps = Fraction(60000, 1001)
        time_base = Fraction(1, 120000)

        timestamps = [
            index * 2002
            for index in range(self.COUNT)
        ]

        result = self.validate(
            timestamps,
            fps=fps,
            time_base=time_base,
        )

        self.assertTrue(result.eligible)
        self.assertEqual(result.max_drift_frames, 0)

    def test_small_integer_jitter(self):
        timestamps = self.timestamps()

        for index in range(1, self.COUNT):
            timestamps[index] += round(
                math.sin(index) * 60
            )

        self.assertTrue(
            self.validate(timestamps).eligible
        )

    def test_reordered_integer_packets(self):
        timestamps = self.timestamps()

        for index in range(1, self.COUNT - 1, 2):
            timestamps[index], timestamps[index + 1] = (
                timestamps[index + 1],
                timestamps[index],
            )

        self.assertTrue(
            self.validate(timestamps).eligible
        )

    def test_duplicate_integer_timestamp(self):
        timestamps = self.timestamps()
        timestamps[100] = timestamps[99]

        result = self.validate(timestamps)

        self.assertFalse(result.eligible)
        self.assertIn("duplicate", result.reason.lower())

    def test_missing_integer_timestamp(self):
        timestamps = self.timestamps()
        del timestamps[100]

        self.assertFalse(
            self.validate(timestamps).eligible
        )

    def test_invalid_integer_timestamp_types(self):
        for value in (None, "750", 750.0, True):
            with self.subTest(value=value):
                timestamps = self.timestamps()
                timestamps[100] = value

                self.assertFalse(
                    self.validate(timestamps).eligible
                )

    def test_nonzero_integer_start(self):
        timestamps = [
            timestamp + 1
            for timestamp in self.timestamps()
        ]

        self.assertFalse(
            self.validate(timestamps).eligible
        )

    def test_invalid_time_base(self):
        for value in (
            Fraction(0),
            Fraction(-1, 90000),
            "1/90000",
            None,
        ):
            with self.subTest(value=value):
                result = validate_frame_ticks(
                    self.timestamps(),
                    value,
                    self.FPS,
                    self.COUNT,
                )

                self.assertFalse(result.eligible)

    def test_invalid_rational_frame_rate(self):
        for value in (
            Fraction(0),
            Fraction(-120),
            120.0,
            None,
        ):
            with self.subTest(value=value):
                result = validate_frame_ticks(
                    self.timestamps(),
                    self.TIME_BASE,
                    value,
                    self.COUNT,
                )

                self.assertFalse(result.eligible)

    def test_excessive_integer_drift(self):
        timestamps = [
            index * 751
            for index in range(self.COUNT)
        ]

        result = self.validate(timestamps)

        self.assertFalse(result.eligible)
        self.assertIn("drift", result.reason.lower())

    def test_excessive_integer_interval_variation(self):
        timestamps = self.timestamps()

        for index in range(1, self.COUNT):
            timestamps[index] += (
                150 if index % 2 else -150
            )

        result = self.validate(timestamps)

        self.assertFalse(result.eligible)
        self.assertIn("interval", result.reason.lower())

    def test_exact_threshold_boundary(self):
        time_base = Fraction(1, 120000)

        timestamps = [
            index * 1000
            for index in range(self.COUNT)
        ]

        timestamps[-1] += 250

        result = self.validate(
            timestamps,
            time_base=time_base,
        )

        self.assertTrue(result.eligible)
        self.assertEqual(result.max_drift_frames, 0.25)
        self.assertEqual(result.max_interval_error_frames, 0.25)

    def test_one_tick_inside_threshold(self):
        timestamps = self.timestamps()
        timestamps[-1] += 187

        self.assertTrue(
            self.validate(timestamps).eligible
        )

    def test_one_tick_outside_threshold(self):
        timestamps = self.timestamps()
        timestamps[-1] += 188

        self.assertFalse(
            self.validate(timestamps).eligible
        )

    def test_invalid_declared_frame_count(self):
        for value in (0, 1, -1, 3600.0, True, None):
            with self.subTest(value=value):
                result = validate_frame_ticks(
                    self.timestamps(),
                    self.TIME_BASE,
                    self.FPS,
                    value,
                )

                self.assertFalse(result.eligible)


class MetadataValidationTests(unittest.TestCase):

    def validate(self, stream=None, container=None, filename="test.mp4"):
        return validate_near_cfr_metadata(
            filename,
            valid_stream() if stream is None else stream,
            valid_container() if container is None else container,
        )

    def test_supported_metadata(self):
        self.assertTrue(self.validate().eligible)

    def test_uppercase_extension(self):
        self.assertTrue(
            self.validate(filename="test.MP4").eligible
        )

    def test_unsupported_extension(self):
        self.assertFalse(
            self.validate(filename="test.mkv").eligible
        )

    def test_unsupported_container(self):
        self.assertFalse(
            self.validate(
                container={"format_name": "matroska,webm"}
            ).eligible
        )

    def test_unsupported_codec(self):
        for codec in ("hevc", "av1", "vp9", None):
            with self.subTest(codec=codec):
                stream = valid_stream()
                stream["codec_name"] = codec

                self.assertFalse(
                    self.validate(stream=stream).eligible
                )

    def test_invalid_frame_rates(self):
        for key in ("r_frame_rate", "avg_frame_rate"):
            for value in ("0/0", "0/1", "-120/1", "N/A", None):
                with self.subTest(key=key, value=value):
                    stream = valid_stream()
                    stream[key] = value

                    self.assertFalse(
                        self.validate(stream=stream).eligible
                    )

    def test_invalid_frame_counts(self):
        for value in ("N/A", None, "0", "1", "-1", "3.5"):
            with self.subTest(value=value):
                stream = valid_stream()
                stream["nb_frames"] = value

                self.assertFalse(
                    self.validate(stream=stream).eligible
                )

    def test_invalid_start_time(self):
        for value in ("0.1", "-0.1", "N/A", "nan", None):
            with self.subTest(value=value):
                stream = valid_stream()
                stream["start_time"] = value

                self.assertFalse(
                    self.validate(stream=stream).eligible
                )

    def test_unsupported_field_order(self):
        for value in ("tt", "bb", "tb", "bt", "unknown", None):
            with self.subTest(value=value):
                stream = valid_stream()
                stream["field_order"] = value

                self.assertFalse(
                    self.validate(stream=stream).eligible
                )


class PacketStructureTests(unittest.TestCase):

    COUNT = 4
    DURATION = 3000

    def packets(self):
        return [
            {
                "pts": index * 750,
                "duration": 750,
                "flags": "K__" if index == 0 else "___",
            }
            for index in range(self.COUNT)
        ]

    def validate(self, packets):
        result, timestamps = validate_packet_structure(
            packets,
            self.COUNT,
            self.DURATION,
            Fraction(1, 90000),
            Fraction(120),
            Fraction(120),
        )

        return result

    def test_valid_packet_structure(self):
        result = self.validate(self.packets())
        self.assertTrue(result.eligible)

    def test_reordered_packets(self):
        packets = self.packets()
        packets.reverse()

        self.assertTrue(self.validate(packets).eligible)

    def test_invalid_packet_list(self):
        for value in (None, {}, "invalid", 123):
            with self.subTest(value=value):
                self.assertFalse(self.validate(value).eligible)

    def test_invalid_packet_object(self):
        packets = self.packets()
        packets[1] = None

        self.assertFalse(self.validate(packets).eligible)

    def test_packet_count_mismatch(self):
        packets = self.packets()
        packets.pop()

        self.assertFalse(self.validate(packets).eligible)

    def test_missing_packet_flags(self):
        packets = self.packets()
        del packets[1]["flags"]

        self.assertFalse(self.validate(packets).eligible)

    def test_unsupported_packet_flags(self):
        for flags in ("_D_", "__C", "K_D", "unknown", ""):
            with self.subTest(flags=flags):
                packets = self.packets()
                packets[1]["flags"] = flags

                self.assertFalse(self.validate(packets).eligible)

    def test_missing_packet_duration(self):
        packets = self.packets()
        del packets[1]["duration"]

        self.assertFalse(self.validate(packets).eligible)

    def test_invalid_packet_duration(self):
        for duration in (0, -750, None, "N/A", 750.5, True):
            with self.subTest(duration=duration):
                packets = self.packets()
                packets[1]["duration"] = duration

                self.assertFalse(self.validate(packets).eligible)

    def test_invalid_packet_pts(self):
        for pts in (None, "N/A", 750.5, True, "1.5"):
            with self.subTest(pts=pts):
                packets = self.packets()
                packets[1]["pts"] = pts

                self.assertFalse(self.validate(packets).eligible)

    def test_negative_packet_pts(self):
        packets = self.packets()
        packets[0]["pts"] = -1

        self.assertFalse(self.validate(packets).eligible)

    def test_total_duration_mismatch(self):
        packets = self.packets()
        packets[1]["duration"] += 188

        result = self.validate(packets)

        self.assertFalse(result.eligible)
        self.assertIn("durations differ", result.reason.lower())

    def test_final_endpoint_mismatch(self):
        packets = self.packets()
        packets[-1]["pts"] += 188

        result = self.validate(packets)

        self.assertFalse(result.eligible)
        self.assertIn("endpoint", result.reason.lower())

    def test_integer_string_metadata(self):
        packets = self.packets()

        for packet in packets:
            packet["pts"] = str(packet["pts"])
            packet["duration"] = str(packet["duration"])

        self.assertTrue(self.validate(packets).eligible)

    def test_small_positive_duration_discrepancy(self):
        packets = self.packets()
        packets[1]["duration"] += 187

        self.assertTrue(self.validate(packets).eligible)

    def test_small_negative_duration_discrepancy(self):
        packets = self.packets()
        packets[1]["duration"] -= 187

        self.assertTrue(self.validate(packets).eligible)

    def test_excessive_negative_duration_discrepancy(self):
        packets = self.packets()
        packets[1]["duration"] -= 188

        self.assertFalse(self.validate(packets).eligible)

    def test_small_positive_endpoint_discrepancy(self):
        packets = self.packets()
        packets[-1]["pts"] += 187

        self.assertTrue(self.validate(packets).eligible)

    def test_small_negative_endpoint_discrepancy(self):
        packets = self.packets()
        packets[-1]["pts"] -= 187

        self.assertTrue(self.validate(packets).eligible)

    def test_excessive_negative_endpoint_discrepancy(self):
        packets = self.packets()
        packets[-1]["pts"] -= 188

        self.assertFalse(self.validate(packets).eligible)

    def test_duration_rejected_by_nominal_grid(self):
        packets = self.packets()
        packets[1]["duration"] += 150

        result, _ = validate_packet_structure(
            packets,
            self.COUNT,
            self.DURATION,
            Fraction(1, 90000),
            Fraction(240),
            Fraction(120),
        )

        self.assertFalse(result.eligible)
        self.assertIn("durations differ", result.reason.lower())

    def test_duration_rejected_by_average_grid(self):
        packets = self.packets()
        packets[1]["duration"] += 150

        result, _ = validate_packet_structure(
            packets,
            self.COUNT,
            self.DURATION,
            Fraction(1, 90000),
            Fraction(120),
            Fraction(240),
        )

        self.assertFalse(result.eligible)
        self.assertIn("durations differ", result.reason.lower())

    def test_duration_accepted_by_both_grids(self):
        packets = self.packets()
        packets[1]["duration"] += 90

        result, _ = validate_packet_structure(
            packets,
            self.COUNT,
            self.DURATION,
            Fraction(1, 90000),
            Fraction(120),
            Fraction(240),
        )

        self.assertTrue(result.eligible)


class InspectionTests(unittest.TestCase):

    def setUp(self):
        self.stream = valid_stream()

        self.media = {
            "format": valid_container(),
            "streams": [self.stream],
        }

        self.media_patch = patch(
            "frame_timing.probe_media",
            return_value=self.media,
        )

        self.stream_patch = patch(
            "frame_timing.video_stream",
            return_value=self.stream,
        )

        self.media_patch.start()
        self.stream_patch.start()

        self.addCleanup(self.media_patch.stop)
        self.addCleanup(self.stream_patch.stop)

    def packet_json(self, timestamps=None):
        if timestamps is None:
            timestamps = uniform_timestamps()

        return json.dumps({
            "packets": [
                {
                    "pts": round(timestamp * 90000),
                    "duration": 750,
                    "flags": "K__" if index % 30 == 0 else "___",
                }
                for index, timestamp in enumerate(timestamps)
            ]
        })

    def test_valid_packet_inspection(self):
        with patch(
            "frame_timing.checked_output",
            return_value=self.packet_json(),
        ) as probe:
            result = inspect_near_cfr("test.mp4")

        self.assertTrue(result.eligible)
        self.assertEqual(result.frame_count, 3600)
        probe.assert_called_once()

    def test_rejected_metadata_skips_packet_probe(self):
        self.stream["codec_name"] = "hevc"

        with patch("frame_timing.checked_output") as probe:
            result = inspect_near_cfr("test.mp4")

        self.assertFalse(result.eligible)
        probe.assert_not_called()

    def test_probe_failure(self):
        with patch(
            "frame_timing.checked_output",
            side_effect=MediaError("FFprobe failed"),
        ):
            result = inspect_near_cfr("test.mp4")

        self.assertFalse(result.eligible)

    def test_invalid_json(self):
        with patch(
            "frame_timing.checked_output",
            return_value="invalid JSON",
        ):
            result = inspect_near_cfr("test.mp4")

        self.assertFalse(result.eligible)

    def test_missing_packet_pts(self):
        data = json.loads(self.packet_json())
        del data["packets"][100]["pts"]

        with patch(
            "frame_timing.checked_output",
            return_value=json.dumps(data),
        ):
            result = inspect_near_cfr("test.mp4")

        self.assertFalse(result.eligible)

    def test_empty_packet_list(self):
        with patch(
            "frame_timing.checked_output",
            return_value='{"packets": []}',
        ):
            result = inspect_near_cfr("test.mp4")

        self.assertFalse(result.eligible)

    def test_nominal_grid_must_pass(self):
        self.stream["r_frame_rate"] = "119/1"

        with patch(
            "frame_timing.checked_output",
            return_value=self.packet_json(),
        ):
            result = inspect_near_cfr("test.mp4")

        self.assertFalse(result.eligible)

    def test_average_grid_must_pass(self):
        self.stream["avg_frame_rate"] = "119/1"

        with patch(
            "frame_timing.checked_output",
            return_value=self.packet_json(),
        ):
            result = inspect_near_cfr("test.mp4")

        self.assertFalse(result.eligible)


class StructuralInspectionTests(unittest.TestCase):

    def setUp(self):
        self.stream = valid_stream()

        self.media = {
            "format": valid_container(),
            "streams": [self.stream],
        }

        self.packets = [
            {
                "pts": index * 750,
                "duration": 750,
                "flags": "K__" if index % 30 == 0 else "___",
            }
            for index in range(3600)
        ]

    def inspect(self, response=None):
        if response is None:
            response = json.dumps({
                "packets": self.packets
            })

        with (
            patch(
                "frame_timing.probe_media",
                return_value=self.media,
            ),
            patch(
                "frame_timing.video_stream",
                return_value=self.stream,
            ),
            patch(
                "frame_timing.checked_output",
                return_value=response,
            ) as probe,
        ):
            result = inspect_near_cfr("test.mp4")

        return result, probe

    def test_multiple_video_streams(self):
        second = valid_stream()
        second["index"] = 1

        self.media["streams"].append(second)

        result, probe = self.inspect()

        self.assertFalse(result.eligible)
        probe.assert_not_called()

    def test_audio_stream_permitted(self):
        self.media["streams"].append({
            "index": 1,
            "codec_type": "audio",
        })

        result, probe = self.inspect()

        self.assertTrue(result.eligible)
        probe.assert_called_once()

    def test_attached_picture_rejected(self):
        self.stream["disposition"]["attached_pic"] = 1

        result, probe = self.inspect()

        self.assertFalse(result.eligible)
        probe.assert_not_called()

    def test_missing_stream_list(self):
        del self.media["streams"]

        result, probe = self.inspect()

        self.assertFalse(result.eligible)
        probe.assert_not_called()

    def test_ambiguous_stream_selection(self):
        different_stream = valid_stream()
        different_stream["index"] = 1

        self.media["streams"] = [different_stream]

        result, probe = self.inspect()

        self.assertFalse(result.eligible)
        probe.assert_not_called()

    def test_invalid_time_base(self):
        for value in (None, "0/1", "1/0", "-1/90000", "N/A"):
            with self.subTest(value=value):
                self.stream["time_base"] = value

                result, probe = self.inspect()

                self.assertFalse(result.eligible)
                probe.assert_not_called()

    def test_invalid_stream_duration(self):
        for value in (None, 0, -1, "N/A", 2700000.5):
            with self.subTest(value=value):
                self.stream["duration_ts"] = value

                result, probe = self.inspect()

                self.assertFalse(result.eligible)
                probe.assert_not_called()

    def test_nonzero_start_pts(self):
        self.stream["start_pts"] = 1

        result, probe = self.inspect()

        self.assertFalse(result.eligible)
        probe.assert_not_called()

    def test_malformed_probe_response(self):
        for response in (
            "null",
            "[]",
            "123",
            '"invalid"',
            '{"packets": null}',
            '{"packets": {}}',
            '{"packets": [null]}',
        ):
            with self.subTest(response=response):
                result, _ = self.inspect(response)

                self.assertFalse(result.eligible)

    def test_malformed_media_metadata(self):
        for value in (None, [], "invalid", 123):
            with self.subTest(value=value):
                self.media = value

                result, probe = self.inspect()

                self.assertFalse(result.eligible)
                probe.assert_not_called()

    def test_probe_timeout_failure(self):
        with (
            patch(
                "frame_timing.probe_media",
                return_value=self.media,
            ),
            patch(
                "frame_timing.video_stream",
                return_value=self.stream,
            ),
            patch(
                "frame_timing.checked_output",
                side_effect=MediaError("FFprobe timed out"),
            ),
        ):
            result = inspect_near_cfr("test.mp4")

        self.assertFalse(result.eligible)


if __name__ == "__main__":
    unittest.main(verbosity=2)