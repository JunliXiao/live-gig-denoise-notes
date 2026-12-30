"""Stage 0: decode the audio track of a phone video to 48 kHz / 24-bit stereo PCM."""

import argparse
import os
import subprocess

from dsp import find_ffmpeg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="Source video or audio file")
    parser.add_argument("--work-dir", default="output", help="Working directory (default: output)")
    args = parser.parse_args()

    stems = os.path.join(args.work_dir, "stems")
    os.makedirs(stems, exist_ok=True)
    out = os.path.join(stems, "00_raw.wav")
    subprocess.run(
        [find_ffmpeg(), "-y", "-i", args.input, "-vn", "-ac", "2", "-ar", "48000", "-c:a", "pcm_s24le", out],
        check=True,
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
