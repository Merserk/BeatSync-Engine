"""Conservative timestamp validation for near-CFR video sources."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

from ffmpeg_runtime import (
    FFPROBE_EXE,
    MediaError,
    checked_output,
    probe_media,
    video_stream,
)

from fractions import Fraction


# Provisional tolerances expressed in source-frame intervals.
MAX_DRIFT_FRAMES = 0.25
MAX_INTERVAL_ERROR_FRAMES = 0.25

SUPPORTED_CODECS = frozenset({"h264"})
SUPPORTED_EXTENSIONS = frozenset({".mp4"})

PROBE_TIMEOUT_SECONDS = 30

MAX_DURATION_ERROR_FRAMES = 0.25


@dataclass(frozen=True)
class FrameTimingResult:
    """Eligibility decision and associated timing diagnostics."""

    eligible: bool
    reason: str
    frame_count: int = 0
    fps: float = 0.0
    max_drift_frames: float = 0.0
    max_interval_error_frames: float = 0.0


def validate_frame_timestamps(
    timestamps: Iterable[float],
    fps: float,
    expected_frames: int,
) -> FrameTimingResult:
    """Validate presentation timestamps against a uniform frame grid."""

    if not math.isfinite(fps) or fps <= 0:
        return FrameTimingResult(False, "Invalid frame rate")

    if expected_frames < 2:
        return FrameTimingResult(False, "Insufficient declared frames")

    try:
        pts = [float(value) for value in timestamps]
    except (ValueError, TypeError, OverflowError):
        return FrameTimingResult(False, "Invalid presentation timestamp")

    count = len(pts)

    if count != expected_frames:
        return FrameTimingResult(
            False,
            "Packet count differs from declared frame count",
            frame_count=count,
            fps=fps,
        )

    if not all(math.isfinite(value) for value in pts):
        return FrameTimingResult(
            False,
            "Non-finite presentation timestamp",
            frame_count=count,
            fps=fps,
        )

    # Encoded packets may arrive in decoding order.
    pts.sort()

    if pts[0] != 0.0:
        return FrameTimingResult(
            False,
            "Non-zero initial presentation timestamp",
            frame_count=count,
            fps=fps,
        )

    max_drift = 0.0
    max_interval_error = 0.0

    for index, timestamp in enumerate(pts):
        drift = abs(timestamp * fps - index)
        max_drift = max(max_drift, drift)

        if index == 0:
            continue

        interval = timestamp - pts[index - 1]

        if interval <= 0:
            return FrameTimingResult(
                False,
                "Duplicate presentation timestamp",
                frame_count=count,
                fps=fps,
            )

        interval_error = abs(interval * fps - 1.0)

        max_interval_error = max(
            max_interval_error,
            interval_error,
        )

    eligible = (
        max_drift <= MAX_DRIFT_FRAMES
        and max_interval_error <= MAX_INTERVAL_ERROR_FRAMES
    )

    if max_drift > MAX_DRIFT_FRAMES:
        reason = "Excessive cumulative timestamp drift"
    elif max_interval_error > MAX_INTERVAL_ERROR_FRAMES:
        reason = "Excessive frame interval variation"
    else:
        reason = "Near-CFR timestamp validation passed"

    return FrameTimingResult(
        eligible=eligible,
        reason=reason,
        frame_count=count,
        fps=fps,
        max_drift_frames=max_drift,
        max_interval_error_frames=max_interval_error,
    )


def validate_frame_ticks(
    timestamps: Iterable[int],
    time_base: Fraction,
    fps: Fraction,
    expected_frames: int,
) -> FrameTimingResult:
    """Validate integer presentation timestamps against an exact frame grid."""

    if not isinstance(time_base, Fraction) or time_base <= 0:
        return FrameTimingResult(False, "Invalid time base")

    if not isinstance(fps, Fraction) or fps <= 0:
        return FrameTimingResult(False, "Invalid frame rate")

    if type(expected_frames) is not int or expected_frames < 2:
        return FrameTimingResult(False, "Insufficient declared frames")

    try:
        pts = list(timestamps)
        fps_value = float(fps)
    except (ValueError, TypeError, OverflowError):
        return FrameTimingResult(False, "Invalid timing data")

    if not math.isfinite(fps_value) or fps_value <= 0:
        return FrameTimingResult(False, "Invalid frame rate")

    count = len(pts)

    if count != expected_frames:
        return FrameTimingResult(
            False,
            "Packet count differs from declared frame count",
            frame_count=count,
            fps=fps_value,
        )

    if any(type(timestamp) is not int for timestamp in pts):
        return FrameTimingResult(
            False,
            "Invalid integer presentation timestamp",
            frame_count=count,
            fps=fps_value,
        )

    # Encoded packets may arrive in decoding order.
    pts.sort()

    if pts[0] != 0:
        return FrameTimingResult(
            False,
            "Non-zero initial presentation timestamp",
            frame_count=count,
            fps=fps_value,
        )

    # Convert timestamp ticks into source-frame intervals.
    # Calculate the rational conversion once, rather than
    # constructing Fraction objects for every packet.
    scale = time_base * fps

    numerator = scale.numerator
    denominator = scale.denominator

    max_drift = 0
    max_interval_error = 0

    previous = None

    for index, timestamp in enumerate(pts):
        drift = abs(
            timestamp * numerator
            - index * denominator
        )

        max_drift = max(max_drift, drift)

        if previous is not None:
            interval = timestamp - previous

            if interval <= 0:
                return FrameTimingResult(
                    False,
                    "Duplicate presentation timestamp",
                    frame_count=count,
                    fps=fps_value,
                )

            interval_error = abs(
                interval * numerator - denominator
            )

            max_interval_error = max(
                max_interval_error,
                interval_error,
            )

        previous = timestamp

    drift_limit = Fraction(str(MAX_DRIFT_FRAMES))
    interval_limit = Fraction(str(MAX_INTERVAL_ERROR_FRAMES))

    drift_valid = (
        max_drift * drift_limit.denominator
        <= denominator * drift_limit.numerator
    )

    interval_valid = (
        max_interval_error * interval_limit.denominator
        <= denominator * interval_limit.numerator
    )

    if not drift_valid:
        reason = "Excessive cumulative timestamp drift"
    elif not interval_valid:
        reason = "Excessive frame interval variation"
    else:
        reason = "Near-CFR timestamp validation passed"

    return FrameTimingResult(
        eligible=drift_valid and interval_valid,
        reason=reason,
        frame_count=count,
        fps=fps_value,
        max_drift_frames=max_drift / denominator,
        max_interval_error_frames=max_interval_error / denominator,
    )


def _strict_integer(value) -> int:
    """Parse integer metadata without silently truncating values."""

    if type(value) is int:
        return value

    if isinstance(value, str):
        text = value.strip()

        if text.startswith(("+", "-")):
            digits = text[1:]
        else:
            digits = text

        if digits and digits.isascii() and digits.isdecimal():
            return int(text)

    raise ValueError(f"Invalid integer metadata: {value!r}")


def _positive_fraction(value) -> Fraction:
    """Parse a strictly positive rational metadata value."""

    if not isinstance(value, str):
        raise ValueError("Expected rational metadata string")

    result = Fraction(value)

    if result <= 0:
        raise ValueError("Expected positive rational metadata")

    return result


def validate_near_cfr_metadata(
    video_file: str,
    stream: Mapping,
    container: Mapping,
) -> FrameTimingResult:
    """Reject unsupported or ambiguous media before packet inspection."""

    if not isinstance(stream, Mapping):
        return FrameTimingResult(False, "Invalid stream metadata")

    if not isinstance(container, Mapping):
        return FrameTimingResult(False, "Invalid container metadata")

    if Path(video_file).suffix.lower() not in SUPPORTED_EXTENSIONS:
        return FrameTimingResult(False, "Unsupported file extension")

    formats = set(str(container.get("format_name", "")).split(","))

    if "mp4" not in formats:
        return FrameTimingResult(False, "Unsupported container")

    if stream.get("codec_name") not in SUPPORTED_CODECS:
        return FrameTimingResult(False, "Unsupported video codec")

    if stream.get("codec_type") != "video":
        return FrameTimingResult(False, "Invalid video stream type")

    disposition = stream.get("disposition")

    if not isinstance(disposition, Mapping):
        return FrameTimingResult(False, "Missing stream disposition")

    if disposition.get("attached_pic") != 0:
        return FrameTimingResult(False, "Attached picture stream")

    if stream.get("field_order") != "progressive":
        return FrameTimingResult(False, "Unsupported or unknown field order")

    try:
        nominal_fps = _positive_fraction(stream.get("r_frame_rate"))
        average_fps = _positive_fraction(stream.get("avg_frame_rate"))

        time_base = _positive_fraction(stream.get("time_base"))

        frame_count = _strict_integer(stream.get("nb_frames"))
        start_pts = _strict_integer(stream.get("start_pts"))
        duration_ticks = _strict_integer(stream.get("duration_ts"))
        stream_index = _strict_integer(stream.get("index"))

        start_time = Fraction(str(stream.get("start_time")))

        fps_value = float(average_fps)

        if not math.isfinite(fps_value) or fps_value <= 0:
            raise ValueError("Invalid average frame rate")

    except (
        ValueError,
        TypeError,
        OverflowError,
        ZeroDivisionError,
    ) as exc:
        return FrameTimingResult(
            False,
            f"Invalid frame timing metadata: {exc}",
        )

    if stream_index < 0:
        return FrameTimingResult(False, "Invalid stream index")

    if frame_count < 2:
        return FrameTimingResult(False, "Insufficient declared frames")

    if start_time != 0 or start_pts != 0:
        return FrameTimingResult(False, "Non-zero stream start time")

    if duration_ticks <= 0:
        return FrameTimingResult(False, "Invalid stream duration")

    return FrameTimingResult(
        eligible=True,
        reason="Metadata validation passed",
        frame_count=frame_count,
        fps=fps_value,
    )


def _duration_error_within_tolerance(
    difference_ticks: int,
    time_base: Fraction,
    fps: Fraction,
) -> bool:
    """Check a duration discrepancy in source-frame intervals."""

    error = abs(difference_ticks) * time_base * fps

    limit = Fraction(str(MAX_DURATION_ERROR_FRAMES))

    return error <= limit


def validate_packet_structure(
    packets,
    expected_frames: int,
    duration_ticks: int,
    time_base: Fraction,
    nominal_fps: Fraction,
    average_fps: Fraction,
) -> tuple[FrameTimingResult, list[int]]:
    """Validate packet structure before evaluating frame timing."""

    def reject(reason):
        return FrameTimingResult(False, reason), []

    if not isinstance(packets, list):
        return reject("Invalid packet list")

    if len(packets) != expected_frames:
        return reject("Packet count differs from declared frame count")

    if expected_frames < 2:
        return reject("Insufficient declared frames")

    timestamps = []

    total_duration = 0
    final_pts = None
    final_duration = None

    for packet in packets:

        if not isinstance(packet, Mapping):
            return reject("Invalid packet object")

        if packet.get("flags") not in ("K__", "___"):
            return reject("Unsupported or missing packet flags")

        try:
            pts = _strict_integer(packet.get("pts"))
            duration = _strict_integer(packet.get("duration"))

        except (ValueError, TypeError, OverflowError):
            return reject("Invalid packet timing metadata")

        if pts < 0:
            return reject("Negative presentation timestamp")

        if duration <= 0:
            return reject("Non-positive packet duration")

        timestamps.append(pts)
        total_duration += duration

        if final_pts is None or pts > final_pts:
            final_pts = pts
            final_duration = duration

    duration_difference = total_duration - duration_ticks

    endpoint_difference = (
        final_pts + final_duration - duration_ticks
    )

    for fps in (nominal_fps, average_fps):
        if not _duration_error_within_tolerance(
            duration_difference,
            time_base,
            fps,
        ):
            return reject(
                "Packet durations differ from stream duration "
                "beyond tolerance"
            )

        if not _duration_error_within_tolerance(
            endpoint_difference,
            time_base,
            fps,
        ):
            return reject(
                "Final presentation endpoint differs from "
                "stream duration beyond tolerance"
            )

    return (
        FrameTimingResult(
            eligible=True,
            reason="Packet structure validation passed",
            frame_count=len(timestamps),
        ),
        timestamps,
    )


def inspect_near_cfr(video_file: str) -> FrameTimingResult:
    """Conservatively classify near-CFR media using integer timestamps."""

    try:
        media = probe_media(video_file)

        if not isinstance(media, Mapping):
            return FrameTimingResult(False, "Invalid media metadata")

        streams = media.get("streams")

        if not isinstance(streams, list):
            return FrameTimingResult(False, "Invalid media stream list")

        if not all(isinstance(item, Mapping) for item in streams):
            return FrameTimingResult(False, "Invalid media stream object")

        video_streams = [
            item for item in streams
            if item.get("codec_type") == "video"
        ]

        if len(video_streams) != 1:
            return FrameTimingResult(
                False,
                "Near-CFR requires exactly one video stream",
            )

        stream = video_stream(video_file)

        metadata = validate_near_cfr_metadata(
            video_file,
            stream,
            media.get("format", {}),
        )

        if not metadata.eligible:
            return metadata

        stream_index = _strict_integer(stream["index"])

        if stream_index != _strict_integer(video_streams[0]["index"]):
            return FrameTimingResult(False, "Ambiguous video stream selection")

        time_base = _positive_fraction(stream["time_base"])
        nominal_fps = _positive_fraction(stream["r_frame_rate"])
        average_fps = _positive_fraction(stream["avg_frame_rate"])
        duration_ticks = _strict_integer(stream["duration_ts"])

        output = checked_output(
            [
                FFPROBE_EXE,
                "-v", "error",
                "-select_streams", str(stream_index),
                "-show_packets",
                "-show_entries", "packet=pts,duration,flags",
                "-of", "json",
                str(video_file),
            ],
            timeout=PROBE_TIMEOUT_SECONDS,
        )

        data = json.loads(output)

        if not isinstance(data, Mapping):
            return FrameTimingResult(False, "Invalid packet probe response")

        structure, timestamps = validate_packet_structure(
            data.get("packets"),
            metadata.frame_count,
            duration_ticks,
            time_base,
            nominal_fps,
            average_fps,
        )

        if not structure.eligible:
            return structure

        nominal_result = validate_frame_ticks(
            timestamps,
            time_base,
            nominal_fps,
            metadata.frame_count,
        )

        if not nominal_result.eligible:
            return nominal_result

        average_result = validate_frame_ticks(
            timestamps,
            time_base,
            average_fps,
            metadata.frame_count,
        )

        return average_result

    except (
        MediaError,
        OSError,
        ValueError,
        TypeError,
        KeyError,
        OverflowError,
        ZeroDivisionError,
    ) as exc:
        return FrameTimingResult(
            False,
            f"Timestamp inspection failed: {exc}",
        )