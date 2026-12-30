"""Stage 6 (optional): mux the restored WAV back into the original video without re-encoding video."""

import argparse
import os
import subprocess

from dsp import find_ffmpeg


def _mux(ffmpeg: str, video: str, audio: str, out_path: str, audio_args: list[str]) -> None:
    cmd = [
        ffmpeg, "-y",
        "-i", video,
        "-i", audio,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-tag:v", "hvc1",
        *audio_args,
        # Required for FFmpeg to preserve Dolby Vision (dvcC/dvvC) metadata in MP4 containers.
        "-strict", "unofficial",
        "-map_metadata", "0",
        "-metadata", "major_brand=",
        "-metadata", "minor_version=",
        "-metadata", "compatible_brands=",
        "-movflags", "use_metadata_tags+faststart",
        out_path,
    ]
    subprocess.run(cmd, check=True)
    print(f"Wrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", help="Original source video (video stream is stream-copied untouched)")
    parser.add_argument("audio", help="Restored WAV audio (e.g. output/v1.wav)")
    parser.add_argument("--out", help="Output MP4 path (default: <audio_stem>.mp4 next to audio)")
    parser.add_argument(
        "--lossless-mov",
        action="store_true",
        help="Also write a lossless QuickTime .mov embedding 24-bit PCM audio directly",
    )
    parser.add_argument("--aac-bitrate", default="320k", help="AAC bitrate for MP4 output (default: 320k)")
    args = parser.parse_args()

    ffmpeg = find_ffmpeg()
    base, _ = os.path.splitext(args.audio)
    out_mp4 = args.out or f"{base}.mp4"

    _mux(ffmpeg, args.video, args.audio, out_mp4, ["-c:a", "aac", "-b:a", args.aac_bitrate])
    if args.lossless_mov:
        out_mov = f"{os.path.splitext(out_mp4)[0]}_lossless.mov"
        _mux(ffmpeg, args.video, args.audio, out_mov, ["-c:a", "pcm_s24le"])


if __name__ == "__main__":
    main()
