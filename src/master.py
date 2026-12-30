"""Stages 4-5: spatial mask, gentle per-stem DSP, non-singing ducking, loudness master, WAV/FLAC export."""

import argparse
import os
import subprocess

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
import yaml
from pedalboard import Compressor, HighpassFilter, HighShelfFilter, Limiter, PeakFilter, Pedalboard

from dsp import apply_board, cosine_ramp, db, find_ffmpeg, gentle_denoise, match_lufs, peak_db
from repair import repair
from spatial import apply_spatial_mask

SR = 48000


def duck_envelope(n: int, sr: int, sections: list) -> np.ndarray:
    """Gain curve that lowers the vocal stem only where nobody is singing (raised-cosine fades)."""
    env = np.ones(n, dtype=np.float32)
    for sec in sections:
        floor = float(10.0 ** (sec["gain_db"] / 20.0))
        fade_out, fade_in = sec.get("fade_out"), sec.get("fade_in")
        out0 = max(0, int(round(fade_out[0] * sr))) if fade_out else 0
        out1 = max(0, int(round(fade_out[1] * sr))) if fade_out else 0
        in0 = min(n, int(round(fade_in[0] * sr))) if fade_in else n
        in1 = min(n, int(round(fade_in[1] * sr))) if fade_in else n
        if fade_out and out1 > out0:
            env[out0:out1] = cosine_ramp(out1 - out0, 1.0, floor)
        if in0 > out1:
            env[out1:in0] = floor
        if fade_in and in1 > in0:
            env[in0:in1] = cosine_ramp(in1 - in0, floor, 1.0)
    return env


def vocal_chain() -> Pedalboard:
    return Pedalboard([
        HighpassFilter(cutoff_frequency_hz=95.0),
        PeakFilter(cutoff_frequency_hz=280.0, gain_db=-1.5, q=1.0),
        PeakFilter(cutoff_frequency_hz=3200.0, gain_db=1.8, q=0.9),
        HighShelfFilter(cutoff_frequency_hz=8500.0, gain_db=1.2, q=0.7),
        Compressor(threshold_db=-18.0, ratio=2.0, attack_ms=15.0, release_ms=160.0),
    ])


def instrumental_chain() -> Pedalboard:
    return Pedalboard([
        HighpassFilter(cutoff_frequency_hz=55.0),
        PeakFilter(cutoff_frequency_hz=160.0, gain_db=-2.2, q=0.9),
        PeakFilter(cutoff_frequency_hz=3000.0, gain_db=-0.8, q=1.0),
        HighShelfFilter(cutoff_frequency_hz=6500.0, gain_db=1.2, q=0.7),
        Compressor(threshold_db=-22.0, ratio=1.6, attack_ms=25.0, release_ms=200.0),
    ])


def report(label: str, data: np.ndarray, sr: int):
    lufs = pyln.Meter(sr).integrated_loudness(data.astype(np.float64))
    print(f"{label:24s} | LUFS {lufs:6.2f} | peak {peak_db(data):6.2f} | rms {db(data):6.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Per-song YAML, see configs/example.yaml")
    parser.add_argument("--work-dir", default="output", help="Working directory (default: output)")
    parser.add_argument("--vocals-file", default="03_vocals.wav", help="Vocal stem inside <work-dir>/stems_44k/")
    parser.add_argument("--tag", default="master", help="Output filename")
    parser.add_argument("--skip-spatial", action="store_true", help="Vocal stem is already spatially masked")
    parser.add_argument("--repair", action="store_true", help="Apply the config's targeted repairs to the instrumental")
    parser.add_argument("--no-denoise", action="store_true", help="Skip the extra noisereduce pass")
    parser.add_argument("--mud-cut-db", type=float, default=0.0, help="Optional master cut around 195 Hz (negative dB)")
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    ffmpeg = find_ffmpeg()
    stems = os.path.join(args.work_dir, "stems_44k")

    def load(path):
        data, sr = sf.read(path, always_2d=True, dtype="float32")
        assert sr == SR, f"{path}: expected {SR} Hz, got {sr}"
        return data

    vocals = load(os.path.join(stems, args.vocals_file))
    inst = load(os.path.join(stems, "03_instrumental.wav"))
    n = min(len(vocals), len(inst))

    if not args.skip_spatial:
        spatial_cfg = cfg.get("spatial")
        if not spatial_cfg:
            raise ValueError("config is missing `spatial` section (or pass --skip-spatial).")
        raw = load(os.path.join(args.work_dir, "stems", "00_raw.wav"))
        crowd = load(os.path.join(stems, "01_removed_crowd.wav"))
        n = min(n, len(raw), len(crowd))
        vocals = apply_spatial_mask(raw[:n], vocals[:n], inst[:n], crowd[:n], SR, spatial_cfg)
        sf.write(os.path.join(stems, "03_vocals_spatial.wav"), np.clip(vocals, -0.99, 0.99), SR, subtype="PCM_24")
    vocals, inst = vocals[:n], inst[:n]

    if not args.no_denoise:
        vocals = gentle_denoise(vocals, SR, prop_decrease=0.25, freq_smooth=500.0, time_smooth=64.0)
        inst = gentle_denoise(inst, SR, prop_decrease=0.35, freq_smooth=400.0, time_smooth=80.0)
    if args.repair and cfg.get("repair"):
        inst = repair(inst, SR, cfg["repair"])

    vocals = vocals * duck_envelope(n, SR, cfg.get("duck") or [])[:, None]
    vocals = match_lufs(apply_board(vocal_chain(), vocals, SR), SR, -16.5)
    inst = match_lufs(apply_board(instrumental_chain(), inst, SR), SR, -18.5)
    sf.write(os.path.join(stems, f"04_vocals_{args.tag}.wav"), vocals, SR, subtype="PCM_24")
    sf.write(os.path.join(stems, f"04_instrumental_{args.tag}.wav"), inst, SR, subtype="PCM_24")

    mixed = vocals + inst
    if abs(args.mud_cut_db) > 1e-6:
        mud = Pedalboard([PeakFilter(cutoff_frequency_hz=195.0, gain_db=args.mud_cut_db, q=1.2)])
        mixed = apply_board(mud, mixed, SR)

    # -14 LUFS with a -1 dBFS sample-peak ceiling
    master = match_lufs(mixed, SR, -14.0)
    ceiling = 10.0 ** (-1.0 / 20.0)
    if float(np.max(np.abs(master))) > ceiling:
        limited = apply_board(Pedalboard([Limiter(threshold_db=-1.0, release_ms=100.0)]), master, SR)
        master = match_lufs(limited, SR, -14.0)
        peak = float(np.max(np.abs(master)))
        if peak > ceiling:
            master = master * (ceiling / peak)

    print(f"\n=== Stats ({args.tag}) ===")
    report("vocals", vocals, SR)
    report("instrumental", inst, SR)
    report("master", master, SR)

    out_wav = os.path.join(args.work_dir, f"{args.tag}.wav")
    out_flac = os.path.join(args.work_dir, f"{args.tag}.flac")
    sf.write(out_wav, master, SR, subtype="PCM_24")
    subprocess.run(
        [ffmpeg, "-y", "-i", out_wav, "-c:a", "flac", "-compression_level", "8", out_flac],
        check=True, capture_output=True,
    )
    same = np.array_equal(sf.read(out_wav, dtype="int32")[0], sf.read(out_flac, dtype="int32")[0])
    print(f"\nExported {out_wav} and {out_flac} (FLAC identical to WAV: {same})")


if __name__ == "__main__":
    main()
