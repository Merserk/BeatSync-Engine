"""CPU-only regression tests for configurable export audio codecs."""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import ffmpeg_processing as media
import ffmpeg_runtime as runtime


FPS = 60
WIDTH = 640
HEIGHT = 360
DURATION = 4
FRAMES = FPS * DURATION


def run(args):
    return runtime.checked_output(
        [media.FFMPEG_PATH, '-nostdin', '-v', 'error', *args],
        timeout=120
    )


def create_fixtures(folder, video_codec):
    clips = []

    for index, pattern in enumerate(('testsrc2', 'smptebars')):
        extension = '.mov' if video_codec == 'prores' else '.mp4'
        clip = folder / f'{video_codec}_{index}{extension}'

        encoder_args = (
            ['-c:v', 'prores_ks', '-profile:v', '3',
             '-pix_fmt', 'yuv422p10le']
            if video_codec == 'prores'
            else ['-c:v', 'libx264', '-pix_fmt', 'yuv420p']
        )

        run([
            '-y', '-f', 'lavfi',
            '-i', f'{pattern}=size={WIDTH}x{HEIGHT}:rate={FPS}',
            '-t', '2', '-an',
            *encoder_args,
            str(clip)
        ])

        clips.append(str(clip))

    return clips


def verify(file, video_codec, audio_codec):
    video = runtime.verify_video(file, FRAMES)

    assert video['codec_name'] == video_codec, video
    assert Fraction(video['avg_frame_rate']) == FPS, video
    assert (video['width'], video['height']) == (WIDTH, HEIGHT), video
    assert abs(float(video['start_time'])) < 1 / FPS, video
    assert abs(float(video['duration']) - DURATION) < 1 / FPS, video

    if video_codec == 'prores':
        assert video['profile'] == 'HQ', video
        assert video['pix_fmt'] == 'yuv422p10le', video
        assert video['codec_tag_string'] == 'apch', video

    streams = runtime.probe_media(file)['streams']
    sound = next(
        (s for s in streams if s['codec_type'] == 'audio'),
        None
    )

    if audio_codec is None:
        assert sound is None, sound
    else:
        assert sound is not None, streams
        assert sound['codec_name'] == audio_codec, sound
        assert sound['sample_rate'] == '48000', sound
        assert sound['channels'] == 2, sound
        assert abs(float(sound['start_time'])) < 1 / FPS, sound
        assert abs(float(sound['duration']) - DURATION) < 1 / FPS, sound

        if audio_codec == 'pcm_s24le':
            assert sound['bits_per_sample'] == 24, sound
        elif audio_codec == 'aac':
            assert sound['profile'] == 'LC', sound

    # Decode the entire output to detect corrupt streams.
    run([
        '-xerror', '-i', str(file),
        '-map', '0', '-f', 'null', '-'
    ])


def main():
    passed = 0

    with TemporaryDirectory(prefix='beatsync_audio_test_') as temp:
        folder = Path(temp)
        music = folder / 'music.wav'

        run([
            '-y', '-f', 'lavfi',
            '-i', 'sine=frequency=997:sample_rate=48000',
            '-t', '5', '-ac', '2',
            '-c:a', 'pcm_s24le',
            str(music)
        ])

        for video_codec in ('h264', 'prores'):
            clips = create_fixtures(folder, video_codec)
            extension = '.mov' if video_codec == 'prores' else '.mp4'
            encoder = 'prores_ks' if video_codec == 'prores' else 'none'

            for fast in ('1', '0'):
                assembly = 'copy' if fast == '1' else 'reencode'

                for selection in ('default', 'pcm_s24le', 'aac', 'silent'):
                    output = folder / (
                        f'{video_codec}_{assembly}_{selection}{extension}'
                    )

                    kwargs = {}

                    if selection in ('pcm_s24le', 'aac'):
                        kwargs['audio_codec'] = selection

                    expected = (
                        None if selection == 'silent'
                        else 'pcm_s24le' if selection == 'default'
                        else selection
                    )

                    with patch.dict(
                        'os.environ',
                        {'BEATSYNC_FAST_CONCAT_COPY': fast}
                    ):
                        media.concatenate_videos_ffmpeg(
                            clips,
                            str(output),
                            audio_file=(
                                None if selection == 'silent'
                                else str(music)
                            ),
                            start_time=0.5,
                            end_time=4.5,
                            use_nvenc=False,
                            gpu_encoder=encoder,
                            fps=FPS,
                            temp_dir=str(folder),
                            output_duration=DURATION,
                            clip_frame_counts=[120, 120],
                            **kwargs
                        )

                    verify(output, video_codec, expected)
                    passed += 1
                    print(f'PASS: {video_codec} / {assembly} / {selection}')

        # Unsupported codecs must be rejected.
        output = folder / 'invalid.mp4'

        try:
            media.concatenate_videos_ffmpeg(
                clips,
                str(output),
                str(music),
                audio_codec='invalid_codec'
            )
        except ValueError as exc:
            assert 'Unsupported audio codec' in str(exc), exc
            assert not output.exists()
        else:
            raise AssertionError('Unsupported audio codec was accepted')

        passed += 1
        print('PASS: invalid codec rejection')

    print(f'\nAll {passed} audio export tests passed.')


if __name__ == '__main__':
    main()