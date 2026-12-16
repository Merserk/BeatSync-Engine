"""Benchmark visual source analysis independently of Qwen and caching."""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))

from video_analysis import _analyze_single_video


def benchmark_video(video_file: Path, use_gpu: bool) -> dict:
    started = time.perf_counter()

    result = _analyze_single_video(
        video_file=str(video_file.resolve()),
        use_gpu=use_gpu,
        enable_ai=False,
        qwen_model_path="",
        audio_profile={},
        defer_ai=True,
    )

    return {
        "filename": video_file.name,
        "duration": result["duration"],
        "fps": result["fps"],
        "candidate_count": result["candidate_count"],
        "elapsed_seconds": time.perf_counter() - started,
        "timings": result["timings"],
        "candidates": result["candidates"],
    }


def collect_videos(directory: Path) -> list[Path]:
    extensions = {".mp4", ".mkv", ".mov", ".avi", ".webm"}

    return sorted(
        path for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


def print_summary(results: list[dict], elapsed: float) -> None:
    source_duration = sum(r["duration"] for r in results)
    candidate_count = sum(r["candidate_count"] for r in results)

    print("\n" + "=" * 60)
    print("VISUAL ANALYSIS BENCHMARK")
    print("=" * 60)

    print(f"Sources analysed:     {len(results)}")
    print(f"Source duration:      {source_duration:.2f}s")
    print(f"Candidates generated: {candidate_count}")
    print(f"Total elapsed:        {elapsed:.3f}s")

    if results:
        times = [r["elapsed_seconds"] for r in results]

        print(f"Mean source time:     {statistics.mean(times):.3f}s")
        print(f"Median source time:   {statistics.median(times):.3f}s")
        print(f"Fastest source:       {min(times):.3f}s")
        print(f"Slowest source:       {max(times):.3f}s")

    if elapsed > 0:
        print(f"Analysis throughput:  {source_duration / elapsed:.2f}x real time")
        print(f"Candidates/second:    {candidate_count / elapsed:.2f}")

    print("\nTiming breakdown:")

    timing_keys = (
        "metadata_seconds",
        "scene_detection_seconds",
        "window_build_seconds",
        "candidate_scoring_seconds",
        "sort_seconds",
    )

    for key in timing_keys:
        total = sum(
            r["timings"].get(key, 0.0)
            for r in results
        )

        percentage = total / elapsed * 100 if elapsed else 0

        print(f"  {key:<30} {total:>9.3f}s ({percentage:5.1f}%)")

    print("\nAnalysis backends:")

    backends = {}

    for result in results:
        backend = result["timings"].get(
            "analysis_decode_backend",
            "Direct analysis / fallback",
        )
        backends[backend] = backends.get(backend, 0) + 1

    for backend, count in sorted(backends.items()):
        print(f"  {backend}: {count}")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark BeatSync visual source analysis."
    )

    parser.add_argument(
        "directory",
        type=Path,
        help="Directory containing source videos.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Maximum number of videos (0 = all).",
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Disable GPU analysis.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("visual_benchmark.json"),
        help="JSON benchmark report destination.",
    )

    args = parser.parse_args()

    if not args.directory.is_dir():
        parser.error("Source directory does not exist.")

    if args.limit < 0:
        parser.error("--limit cannot be negative.")

    videos = collect_videos(args.directory)

    if args.limit:
        videos = videos[:args.limit]

    if not videos:
        parser.error("No supported video files found.")

    use_gpu = not args.cpu
    results = []

    print(f"Benchmark sources: {len(videos)}")
    print(f"GPU requested: {use_gpu}")
    print("Qwen inference: disabled")
    print("Persistent analysis cache: bypassed")

    started = time.perf_counter()

    for index, video in enumerate(videos, start=1):
        print(f"\n[{index}/{len(videos)}] {video.name}")

        result = benchmark_video(video, use_gpu)
        results.append(result)

    elapsed = time.perf_counter() - started

    print_summary(results, elapsed)

    report = {
        "gpu_requested": use_gpu,
        "source_count": len(results),
        "elapsed_seconds": elapsed,
        "results": results,
    }

    args.output.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(f"\nReport saved to: {args.output.resolve()}")


if __name__ == "__main__":
    main()