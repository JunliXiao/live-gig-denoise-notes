import os
import argparse
import subprocess
import numpy as np
import soundfile as sf
import noisereduce as nr
import pyloudnorm as pyln
import librosa
import librosa.display
import matplotlib.pyplot as plt
from pedalboard import (
    Pedalboard,
    HighpassFilter,
    PeakFilter,
    HighShelfFilter,
    Compressor,
    Limiter,
    NoiseGate,
)
from scipy.signal import welch

STEMS_DIR = os.path.abspath(os.path.join("output", "stems"))
OUT_DIR = os.path.abspath("output")
FFMPEG_EXE = os.path.abspath(os.path.join(".venv", "Scripts", "ffmpeg.exe"))


def to_channel_first(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.T, dtype=np.float32)


def to_samples_first(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.T, dtype=np.float32)


def gentle_denoise(audio: np.ndarray, sr: int, prop_decrease: float, freq_smooth: float, time_smooth: float) -> np.ndarray:
    out = np.zeros_like(audio, dtype=np.float32)
    for ch in range(audio.shape[1]):
        out[:, ch] = nr.reduce_noise(
            y=audio[:, ch],
            sr=sr,
            stationary=True,
            prop_decrease=prop_decrease,
            freq_mask_smooth_hz=freq_smooth,
            time_mask_smooth_ms=time_smooth,
        )
    return out


def match_lufs(audio: np.ndarray, sr: int, target_lufs: float) -> np.ndarray:
    meter = pyln.Meter(sr)
    cur = meter.integrated_loudness(audio.astype(np.float64))
    gain = 10.0 ** ((target_lufs - cur) / 20.0)
    return (audio * gain).astype(np.float32)


def stats_summary(label: str, data: np.ndarray, sr: int):
    peak_db = 20 * np.log10(float(np.max(np.abs(data))) + 1e-12)
    rms_db = 20 * np.log10(float(np.sqrt(np.mean(data ** 2))) + 1e-12)
    intro_db = 20 * np.log10(float(np.sqrt(np.mean(data[int(5 * sr):int(15 * sr)] ** 2))) + 1e-12)
    song_db = 20 * np.log10(float(np.sqrt(np.mean(data[int(25 * sr):int(240 * sr)] ** 2))) + 1e-12)
    lufs = pyln.Meter(sr).integrated_loudness(data.astype(np.float64))
    mono = np.mean(data, axis=1)
    f, pxx = welch(mono, fs=sr, nperseg=8192)
    tot = np.sum(pxx) + 1e-18
    bands = [
        np.sum(pxx[f < 80]) / tot * 100,
        np.sum(pxx[(f >= 80) & (f < 250)]) / tot * 100,
        np.sum(pxx[(f >= 250) & (f < 1000)]) / tot * 100,
        np.sum(pxx[(f >= 1000) & (f < 4000)]) / tot * 100,
        np.sum(pxx[f >= 4000]) / tot * 100,
    ]
    print(
        f"{label:24s} | LUFS {lufs:6.2f} | peak {peak_db:6.2f} | rms {rms_db:6.2f} "
        f"| intro {intro_db:6.2f} | song {song_db:6.2f} "
        f"| bands: {bands[0]:4.1f}/{bands[1]:4.1f}/{bands[2]:4.1f}/{bands[3]:4.1f}/{bands[4]:4.1f}%"
    )


def save_comparison_plot(raw: np.ndarray, master: np.ndarray, sr: int, out_png: str):
    raw_m = librosa.resample(np.mean(raw, axis=1), orig_sr=sr, target_sr=22050)
    mas_m = librosa.resample(np.mean(master, axis=1), orig_sr=sr, target_sr=22050)
    sr_p = 22050

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True, sharey=True)
    S_raw = librosa.power_to_db(librosa.feature.melspectrogram(y=raw_m, sr=sr_p, n_mels=128, fmax=11025), ref=np.max)
    S_mas = librosa.power_to_db(librosa.feature.melspectrogram(y=mas_m, sr=sr_p, n_mels=128, fmax=11025), ref=np.max)

    librosa.display.specshow(S_raw, x_axis="time", y_axis="mel", sr=sr_p, fmax=11025, ax=axes[0])
    axes[0].set_title("Before: Raw Phone Recording (00_raw.wav)")

    librosa.display.specshow(S_mas, x_axis="time", y_axis="mel", sr=sr_p, fmax=11025, ax=axes[1])
    axes[1].set_title("After: AI Crowd Removal + AI DeNoise + Per-Stem DSP Master")

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved comparison plot: {out_png}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", default="", help="Optional filename tag, e.g. v2_gated")
    parser.add_argument("--vocal-gate-db", type=float, default=None, help="Soft expander/gate threshold on vocals (dBFS)")
    parser.add_argument("--vocal-gate-ratio", type=float, default=5.0, help="Soft expander/gate ratio")
    parser.add_argument("--vocal-gate-release", type=float, default=260.0, help="Soft expander/gate release (ms)")
    parser.add_argument("--vocals-file", default="03_vocals.wav", help="Vocal stem filename inside output/stems/")
    args = parser.parse_args()

    suffix = f"_{args.tag}" if args.tag else ""

    raw, sr_raw = sf.read(os.path.join(STEMS_DIR, "00_raw.wav"), always_2d=True, dtype="float32")
    vocals, sr_v = sf.read(os.path.join(STEMS_DIR, args.vocals_file), always_2d=True, dtype="float32")
    inst, sr_i = sf.read(os.path.join(STEMS_DIR, "03_instrumental.wav"), always_2d=True, dtype="float32")

    assert sr_raw == sr_v == sr_i
    sr = sr_raw
    min_len = min(len(vocals), len(inst))
    vocals = vocals[:min_len]
    inst = inst[:min_len]

    print(f"=== Input Stems (tag='{args.tag}', vocals='{args.vocals_file}', gate={args.vocal_gate_db} dB) ===")
    stats_summary("00_raw", raw, sr)
    stats_summary("vocals (input)", vocals, sr)
    stats_summary("03_instrumental (raw AI)", inst, sr)

    # 1. Gentle stationary floor cleanup per stem
    print("\nApplying gentle per-stem noise floor cleanup...", flush=True)
    vocals_dn = gentle_denoise(vocals, sr, prop_decrease=0.35, freq_smooth=500.0, time_smooth=64.0)
    inst_dn = gentle_denoise(inst, sr, prop_decrease=0.45, freq_smooth=400.0, time_smooth=80.0)

    # 2. Vocal DSP chain (Gate/Expander BEFORE Compressor so pauses/chatter are never boosted)
    vocal_plugins = [
        HighpassFilter(cutoff_frequency_hz=95.0),
    ]
    if args.vocal_gate_db is not None:
        vocal_plugins.append(
            NoiseGate(
                threshold_db=args.vocal_gate_db,
                ratio=args.vocal_gate_ratio,
                attack_ms=8.0,
                release_ms=args.vocal_gate_release,
            )
        )
    vocal_plugins.extend([
        PeakFilter(cutoff_frequency_hz=280.0, gain_db=-1.5, q=1.0),
        PeakFilter(cutoff_frequency_hz=3200.0, gain_db=2.0, q=0.9),
        HighShelfFilter(cutoff_frequency_hz=8500.0, gain_db=1.5, q=0.7),
        Compressor(threshold_db=-20.0, ratio=2.2, attack_ms=15.0, release_ms=150.0),
    ])
    vocal_board = Pedalboard(vocal_plugins)
    vocals_proc = to_samples_first(vocal_board(to_channel_first(vocals_dn), sr))

    # 3. Instrumental DSP chain
    inst_board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=55.0),
        PeakFilter(cutoff_frequency_hz=160.0, gain_db=-2.5, q=0.9),
        PeakFilter(cutoff_frequency_hz=3000.0, gain_db=-1.0, q=1.0),
        HighShelfFilter(cutoff_frequency_hz=6500.0, gain_db=1.5, q=0.7),
        Compressor(threshold_db=-22.0, ratio=1.8, attack_ms=25.0, release_ms=200.0),
    ])
    inst_proc = to_samples_first(inst_board(to_channel_first(inst_dn), sr))

    # 4. Restore intentional natural live balance
    vocals_bal = match_lufs(vocals_proc, sr, -16.5)
    inst_bal = match_lufs(inst_proc, sr, -18.5)

    sf.write(os.path.join(STEMS_DIR, f"04_vocals_dsp{suffix}.wav"), vocals_bal, sr, subtype="PCM_24")
    sf.write(os.path.join(STEMS_DIR, f"04_instrumental_dsp{suffix}.wav"), inst_bal, sr, subtype="PCM_24")

    # 5. Sum stems and loudness normalize to -14.0 LUFS with true-peak safety (-1.0 dBFS ceiling)
    mixed = vocals_bal + inst_bal
    mixed_norm = match_lufs(mixed, sr, -14.0)

    peak_before = float(np.max(np.abs(mixed_norm)))
    ceiling = 10.0 ** (-1.0 / 20.0)
    if peak_before > ceiling:
        lim = Pedalboard([Limiter(threshold_db=-1.0, release_ms=100.0)])
        limited = to_samples_first(lim(to_channel_first(mixed_norm), sr))
        master = match_lufs(limited, sr, -14.0)
        peak_after = float(np.max(np.abs(master)))
        if peak_after > ceiling:
            master = master * (ceiling / peak_after)
    else:
        master = mixed_norm

    print("\n=== Processed Stems & Master ===")
    stats_summary(f"04_vocals_dsp{suffix}", vocals_bal, sr)
    stats_summary(f"04_instrumental_dsp{suffix}", inst_bal, sr)
    stats_summary(f"FINAL_MASTER{suffix}", master, sr)

    # 6. Export Lossless 24-bit WAV and 24-bit FLAC
    out_wav = os.path.join(OUT_DIR, f"song_cleaned{suffix}.wav")
    out_flac = os.path.join(OUT_DIR, f"song_cleaned{suffix}.flac")

    sf.write(out_wav, master, sr, subtype="PCM_24")
    print(f"\nExported WAV:  {out_wav} ({os.path.getsize(out_wav) / (1024*1024):.2f} MB)")

    cmd = [
        FFMPEG_EXE, "-y", "-i", out_wav,
        "-c:a", "flac", "-compression_level", "8",
        out_flac,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    print(f"Exported FLAC: {out_flac} ({os.path.getsize(out_flac) / (1024*1024):.2f} MB)")

    if not suffix:
        save_comparison_plot(raw[:min_len], master, sr, os.path.join(OUT_DIR, "comparison_before_after.png"))


if __name__ == "__main__":
    main()
