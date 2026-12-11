
"""Regression tests for video analysis cache identity."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import video_analysis


def signature(path):
    return video_analysis._video_signature(
        str(path), False, None
    )


def refresh_timestamp(path):
    stat = path.stat()
    os.utime(
        path,
        ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000),
    )


def create_file(path, content=b"test footage"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def main():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        uploads = root / "input" / "gradio_uploads"

        with patch.object(video_analysis, "ROOT_DIR", str(root)):

            # 1. Gradio refreshing an upload timestamp.
            upload = create_file(
                uploads / ("a" * 64) / "video.mp4"
            )
            original = signature(upload)

            refresh_timestamp(upload)

            assert signature(upload) == original, (
                "Upload timestamp invalidated the cache"
            )
            print("PASS: Gradio timestamp refresh")

            # 2. Gradio recreating an identical upload.
            content = upload.read_bytes()
            upload.unlink()
            create_file(upload, content)
            refresh_timestamp(upload)

            assert signature(upload) == original, (
                "Recreated upload invalidated the cache"
            )
            print("PASS: Gradio upload recreation")

            # 3. Changed content with the same filename and size.
            modified = create_file(
                uploads / ("b" * 64) / "video.mp4",
                b"new footage!",
            )

            assert modified.stat().st_size == upload.stat().st_size
            assert signature(modified) != original, (
                "Changed upload reused stale cache"
            )
            print("PASS: Changed upload content")

            # 4. Same content with a different filename.
            renamed = create_file(
                uploads / ("a" * 64) / "renamed.mp4"
            )

            assert signature(renamed) != original, (
                "Renamed upload reused old cache identity"
            )
            print("PASS: Renamed upload")

            # 5. Ordinary local file timestamp invalidation.
            local = create_file(root / "local" / "video.mp4")
            before = signature(local)

            refresh_timestamp(local)

            assert signature(local) != before, (
                "Local timestamp invalidation was lost"
            )
            print("PASS: Ordinary local timestamp")

            # 6. File size invalidation.
            before = signature(upload)
            upload.write_bytes(b"longer test footage")

            assert signature(upload) != before, (
                "File size invalidation was lost"
            )
            print("PASS: File size change")

            # 7. Invalid hash directory uses timestamp fallback.
            invalid = create_file(
                uploads / ("z" * 64) / "video.mp4"
            )
            before = signature(invalid)

            refresh_timestamp(invalid)

            assert signature(invalid) != before, (
                "Invalid hash directory bypassed timestamp"
            )
            print("PASS: Invalid hash directory")

            # 8. Hash-shaped directory outside Gradio's root.
            external = create_file(
                root / "external" / ("a" * 64) / "video.mp4"
            )
            before = signature(external)

            refresh_timestamp(external)

            assert signature(external) != before, (
                "External directory bypassed timestamp"
            )
            print("PASS: External hash-shaped directory")

            # 9. AI model identity remains part of the signature.
            with patch.object(
                video_analysis,
                "_qwen_backend_signature_token",
                return_value="model_a",
            ):
                before = video_analysis._video_signature(
                    str(upload), True, None
                )

            with patch.object(
                video_analysis,
                "_qwen_backend_signature_token",
                return_value="model_b",
            ):
                after = video_analysis._video_signature(
                    str(upload), True, None
                )

            assert before != after, (
                "AI model change did not invalidate cache"
            )
            print("PASS: AI model identity")

    print("\nAll 9 cache regression tests passed.", flush=True)


if __name__ == "__main__":
    main()
