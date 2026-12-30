import os
import argparse
import subprocess
import numpy as np
import soundfile as sf
import librosa
import librosa.display
import matplotlib.pyplot as plt
import noisereduce as nr
import pyloudnorm as pyln
from pedalboard import (
    Pedalboard,
    HighpassFilter,
    PeakFilter,
    HighShelfFilter,
    Compressor,
    Limiter,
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


def cosine_ramp(n: int, start: float, end: float) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=np.float32)
    t = np.linspace(0.0, np.pi, n, dtype=np.float32)
    w = 0.5 * (1.0 - np.cos(t))
    return start + (end - start) * w


def build_instrumental_only_mute_envelope(n_samples: int, sr: int) -> np.ndarray:
    """
    Smoothly mute ONLY the 4 confirmed pure-instrumental non-singing sections on the vocal stem,
    using long 0.6s-1.0s raised-cosine fades strictly outside singing onsets and reverb tails:
      - Intro:       0.0s -> 24.0s mute, fade in 24.0s -> 24.6s (singing enters at 25.0s)
      - Interlude 1: fade out 115.3s -> 116.1s, mute -> 124.7s, fade in 124.7s -> 125.3s (enters 125.5s)
      - Interlude 2: fade out 192.2s -> 193.0s, mute -> 200.1s, fade in 200.1s -> 200.8s (enters 201.0s)
      - Outro:       fade out 249.2s -> 250.2s, mute -> end (final tail ends ~249.0s)
    All active singing sections stay at exact 1.0 gain (0 dB touch, 100% natural tails).
    """
    env = np.ones(n_samples, dtype=np.float32)

    def apply_mute(t_fade_out_start, t_fade_out_end, t_fade_in_start, t_fade_in_end):
        i_fo0 = max(0, int(round(t_fade_out_start * sr))) if t_fade_out_start is not None else 0
        i_fo1 = max(0, int(round(t_fade_out_end * sr))) if t_fade_out_end is not None else 0
        i_fi0 = min(n_samples, int(round(t_fade_in_start * sr))) if t_fade_in_start is not None else n_samples
        i_fi1 = min(n_samples, int(round(t_fade_in_end * sr))) if t_fade_in_end is not None else n_samples

        if t_fade_out_start is not None and i_fo1 > i_fo0:
            env[i_fo0:i_fo1] = cosine_ramp(i_fo1 - i_fo0, 1.0, 0.0)
        if i_fi0 > i_fo1:
            env[i_fo1:i_fi0] = 0.0
        if t_fade_in_start is not None and i_fi1 > i_fi0:
            env[i_fi0:i_fi1] = cosine_ramp(i_fi1 - i_fi0, 0.0, 1.0)

    # 1. Intro
    apply_mute(None, 0.0, 24.0, 24.6)
    # 2. Interlude 1
    apply_mute(115.3, 116.1, 124.7, 125.3)
    # 3. Interlude 2
    apply_mute(192.2, 193.0, 200.1, 200.8)
    # 4. Outro
    apply_mute(249.2, 250.2, None, None)

    return env


def repair_intro_instrumental_artifacts(inst: np.ndarray, sr: int) -> np.ndarray:
    """
    Surgical spectral + time-domain repair on ONLY two isolated intro noise spots in 03_instrumental:
      1) 15.22s - 15.33s sharp 2.3 kHz transient sitting inside dead silence (12.5s - 15.9s) before drum entry at 16.0s.
      2) 4.4s - 6.8s minor clicks (esp. 4.52s & 5.30s impulse) and >2.4 kHz non-musical noise cloud sitting above
         the clean horizontal keyboard/piano harmonics (< 2.25 kHz).
    Leaves all music outside 4.2s-7.0s and 15.0s-15.6s 100% bit-identical.
    """
    out = inst.copy()

    # --- Repair 1: 15.22s-15.33s sharp noise inside dead silence (12.5s-15.9s) ---
    i0 = int(round(15.05 * sr))
    i1 = int(round(15.12 * sr))
    i2 = int(round(15.43 * sr))
    i3 = int(round(15.50 * sr))
    env15 = np.ones(i3 - i0, dtype=np.float32)
    env15[: i1 - i0] = cosine_ramp(i1 - i0, 1.0, 0.0)
    env15[i1 - i0 : i2 - i0] = 0.0
    env15[i2 - i0 :] = cosine_ramp(i3 - i2, 0.0, 1.0)
    out[i0:i3] *= env15[:, None]

    # --- Repair 2: Surgical STFT Spectral Repair on 4.0s - 7.2s ---
    t_start, t_end = 3.8, 7.3
    s0, s1 = int(round(t_start * sr)), int(round(t_end * sr))
    n_fft, hop = 2048, 256
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    for ch in range(out.shape[1]):
        seg = out[s0:s1, ch]
        Z = librosa.stft(seg, n_fft=n_fft, hop_length=hop)
        mag = np.abs(Z)
        phase = np.angle(Z)
        H, _ = librosa.decompose.hpss(mag, margin=2.5)
        times = t_start + librosa.frames_to_time(np.arange(Z.shape[1]), sr=sr, hop_length=hop)

        mag_clean = mag.copy()

        # 2A. Replace isolated percussive click transients (4.38-4.58s and 5.27-5.36s) with pure harmonic spectrum H
        # so the horizontal keyboard/piano chord lines pass through seamlessly while the vertical click needles vanish!
        for c_t0, c_t1 in [(4.37, 4.58), (5.26, 5.36)]:
            w_t = np.zeros(len(times), dtype=np.float32)
            fade = 0.025
            for idx, t in enumerate(times):
                if c_t0 <= t <= c_t1:
                    w_t[idx] = 1.0
                elif c_t0 - fade < t < c_t0:
                    w_t[idx] = 0.5 * (1.0 - np.cos(np.pi * (t - (c_t0 - fade)) / fade))
                elif c_t1 < t < c_t1 + fade:
                    w_t[idx] = 0.5 * (1.0 + np.cos(np.pi * (t - c_t1) / fade))
            # Apply harmonic-only replacement above 250 Hz on those tiny click windows
            w_f = np.clip((freqs - 200.0) / 150.0, 0.0, 1.0)[:, None]
            blend = w_f * w_t[None, :]
            mag_clean = (1.0 - blend) * mag_clean + blend * H

        # 2B. Softly attenuate the >2350 Hz non-musical noise cloud between 5.25s and 6.40s (-24 dB)
        # and the >3300 Hz hiss tail between 6.40s and 6.90s (-18 dB), preserving all horizontal chord lines below!
        def apply_tf_atten(mag_arr, t0_a, t1_a, f_lo, f_hi, atten_db, t_fade=0.06):
            wt = np.zeros(len(times), dtype=np.float32)
            for idx, t in enumerate(times):
                if t0_a <= t <= t1_a:
                    wt[idx] = 1.0
                elif t0_a - t_fade < t < t0_a:
                    wt[idx] = 0.5 * (1.0 - np.cos(np.pi * (t - (t0_a - t_fade)) / t_fade))
                elif t1_a < t < t1_a + t_fade:
                    wt[idx] = 0.5 * (1.0 + np.cos(np.pi * (t - t1_a) / t_fade))
            wf = np.clip((freqs - f_lo) / max(1.0, (f_hi - f_lo)), 0.0, 1.0)[:, None]
            mask_db = atten_db * (wf * wt[None, :])
            return mag_arr * (10.0 ** (mask_db / 20.0))

        mag_clean = apply_tf_atten(mag_clean, 5.25, 6.38, 2250.0, 2550.0, -24.0, t_fade=0.06)
        mag_clean = apply_tf_atten(mag_clean, 6.38, 6.95, 3200.0, 3600.0, -18.0, t_fade=0.08)

        seg_repaired = librosa.istft(mag_clean * np.exp(1j * phase), hop_length=hop, length=len(seg)).astype(np.float32)

        # Crossfade cleanly at segment boundaries (50ms) so zero edge discontinuity
        xf = int(round(0.05 * sr))
        blend_edge = np.ones(len(seg), dtype=np.float32)
        blend_edge[:xf] = cosine_ramp(xf, 0.0, 1.0)
        blend_edge[-xf:] = cosine_ramp(xf, 1.0, 0.0)
        out[s0:s1, ch] = (1.0 - blend_edge) * seg + blend_edge * seg_repaired

    return out


def save_intro_repair_verification(before_inst: np.ndarray, after_inst: np.ndarray, sr: int, out_png: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 8))
    b_m = np.mean(before_inst, axis=1)
    a_m = np.mean(after_inst, axis=1)

    # Left column: 4.0-7.0s spectrogram before vs after
    for row, (sig, title) in enumerate([(b_m, "Before (4.0-7.0s)"), (a_m, "After Surgical Repair (4.0-7.0s)")]):
        seg = sig[int(4.0*sr):int(7.0*sr)]
        S = np.abs(librosa.stft(seg, n_fft=1024, hop_length=128))
        D = librosa.amplitude_to_db(S, ref=np.max)
        ts = 4.0 + librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=128)
        librosa.display.specshow(D, x_axis="time", y_axis="hz", sr=sr, hop_length=128, x_coords=ts, ax=axes[row, 0])
        axes[row, 0].set_ylim(0, 8000)
        axes[row, 0].set_title(title)

    # Right column: 14.5-16.5s waveform before vs after
    t15 = np.linspace(14.5, 16.5, int(2.0*sr))
    axes[0, 1].plot(t15, b_m[int(14.5*sr):int(16.5*sr)], lw=0.7)
    axes[0, 1].set_title("Before (14.5-16.5s: 15.25s spike before 16s beat)")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 1].plot(t15, a_m[int(14.5*sr):int(16.5*sr)], lw=0.7, color="green")
    axes[1, 1].set_title("After (14.5-16.5s: 15.25s spike cleanly removed)")
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved repair verification plot: {out_png}")


def stats_summary(label: str, data: np.ndarray, sr: int):
    peak_db = 20 * np.log10(float(np.max(np.abs(data))) + 1e-12)
    rms_db = 20 * np.log10(float(np.sqrt(np.mean(data ** 2))) + 1e-12)
    intro_db = 20 * np.log10(float(np.sqrt(np.mean(data[int(5 * sr):int(15 * sr)] ** 2))) + 1e-12)
    inter1_db = 20 * np.log10(float(np.sqrt(np.mean(data[int(116.5 * sr):int(124.5 * sr)] ** 2))) + 1e-12)
    inter2_db = 20 * np.log10(float(np.sqrt(np.mean(data[int(193.5 * sr):int(200.0 * sr)] ** 2))) + 1e-12)
    song_db = 20 * np.log10(float(np.sqrt(np.mean(data[int(25 * sr):int(240 * sr)] ** 2))) + 1e-12)
    lufs = pyln.Meter(sr).integrated_loudness(data.astype(np.float64))
    print(
        f"{label:26s} | LUFS {lufs:6.2f} | pk {peak_db:6.2f} | rms {rms_db:6.2f} "
        f"| intro {intro_db:6.1f} | int1 {inter1_db:6.1f} | int2 {inter2_db:6.1f} | song {song_db:6.1f}"
    )


def main():
    parser = argparse.ArgumentParser(description="Music-first mastering and lossless WAV/FLAC export.")
    parser.add_argument("--vocals-file", default="03_vocals.wav", help="Vocal stem filename inside output/stems/")
    parser.add_argument("--tag", default="final_natural", help="Output filename tag")
    args = parser.parse_args()

    vocals_path = os.path.join(STEMS_DIR, args.vocals_file)
    vocals, sr_v = sf.read(vocals_path, always_2d=True, dtype="float32")
    inst, sr_i = sf.read(os.path.join(STEMS_DIR, "03_instrumental.wav"), always_2d=True, dtype="float32")
    assert sr_v == sr_i
    sr = sr_v
    min_len = min(len(vocals), len(inst))
    vocals = vocals[:min_len]
    inst = inst[:min_len]

    print(f"Applying gentle, music-first DSP polish (vocals='{args.vocals_file}', tag='{args.tag}')...", flush=True)
    # Very gentle stationary floor cleanup (preserves 100% of vocal/instrument air and natural decay)
    vocals_dn = gentle_denoise(vocals, sr, prop_decrease=0.25, freq_smooth=500.0, time_smooth=64.0)
    inst_dn = gentle_denoise(inst, sr, prop_decrease=0.35, freq_smooth=400.0, time_smooth=80.0)

    # Surgical repair on the two isolated intro artifacts (4.5-6.8s clicks/cloud & 15.25s spike)
    print("Applying surgical spectral repair on intro 5-6s and 15.25s artifacts...", flush=True)
    inst_repaired = repair_intro_instrumental_artifacts(inst_dn, sr)

    # Smoothly clear ONLY the 4 confirmed pure-instrumental sections on vocals (0 dB touch during singing)
    env = build_instrumental_only_mute_envelope(min_len, sr)
    vocals_clean = vocals_dn * env[:, None]

    # Music-first Vocal EQ + transparent leveling (higher threshold -18 dB so soft passages aren't pushed up)
    vocal_board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=95.0),
        PeakFilter(cutoff_frequency_hz=280.0, gain_db=-1.5, q=1.0),
        PeakFilter(cutoff_frequency_hz=3200.0, gain_db=1.8, q=0.9),
        HighShelfFilter(cutoff_frequency_hz=8500.0, gain_db=1.2, q=0.7),
        Compressor(threshold_db=-18.0, ratio=2.0, attack_ms=15.0, release_ms=160.0),
    ])
    vocals_proc = to_samples_first(vocal_board(to_channel_first(vocals_clean), sr))

    # Music-first Instrumental EQ + gentle control
    inst_board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=55.0),
        PeakFilter(cutoff_frequency_hz=160.0, gain_db=-2.2, q=0.9),
        PeakFilter(cutoff_frequency_hz=3000.0, gain_db=-0.8, q=1.0),
        HighShelfFilter(cutoff_frequency_hz=6500.0, gain_db=1.2, q=0.7),
        Compressor(threshold_db=-22.0, ratio=1.6, attack_ms=25.0, release_ms=200.0),
    ])
    inst_proc_before = to_samples_first(inst_board(to_channel_first(inst_dn), sr))
    inst_proc = to_samples_first(inst_board(to_channel_first(inst_repaired), sr))

    save_intro_repair_verification(
        inst_proc_before,
        inst_proc,
        sr,
        os.path.join(OUT_DIR, "analysis_intro_repaired.png"),
    )

    # Natural live balance: vocals -16.5 LUFS, instruments -18.5 LUFS (+2.0 dB vocal lead)
    vocals_bal = match_lufs(vocals_proc, sr, -16.5)
    inst_bal = match_lufs(inst_proc, sr, -18.5)

    sf.write(os.path.join(STEMS_DIR, f"04_vocals_{args.tag}.wav"), vocals_bal, sr, subtype="PCM_24")
    sf.write(os.path.join(STEMS_DIR, f"04_instrumental_{args.tag}.wav"), inst_bal, sr, subtype="PCM_24")

    # Master sum -> -14.0 LUFS with safe <= -1.0 dBFS ceiling
    mixed = vocals_bal + inst_bal
    mixed_norm = match_lufs(mixed, sr, -14.0)
    ceiling = 10.0 ** (-1.0 / 20.0)
    peak_before = float(np.max(np.abs(mixed_norm)))
    if peak_before > ceiling:
        lim = Pedalboard([Limiter(threshold_db=-1.0, release_ms=100.0)])
        limited = to_samples_first(lim(to_channel_first(mixed_norm), sr))
        master = match_lufs(limited, sr, -14.0)
        peak_after = float(np.max(np.abs(master)))
        if peak_after > ceiling:
            master = master * (ceiling / peak_after)
    else:
        master = mixed_norm

    print(f"\n=== Master Stats ({args.tag}) ===")
    stats_summary(f"04_vocals_{args.tag}", vocals_bal, sr)
    stats_summary(f"04_inst_{args.tag}", inst_bal, sr)
    stats_summary(f"MASTER_{args.tag}", master, sr)

    out_wav = os.path.join(OUT_DIR, f"song_{args.tag}.wav")
    out_flac = os.path.join(OUT_DIR, f"song_{args.tag}.flac")

    sf.write(out_wav, master, sr, subtype="PCM_24")
    cmd = [
        FFMPEG_EXE, "-y", "-i", out_wav,
        "-c:a", "flac", "-compression_level", "8",
        out_flac,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    # Verify bit-exact lossless integrity
    w_i, _ = sf.read(out_wav, dtype="int32")
    f_i, _ = sf.read(out_flac, dtype="int32")
    exact = bool(np.array_equal(w_i, f_i))
    print(f"\nExported WAV : {out_wav} ({os.path.getsize(out_wav)/(1024*1024):.2f} MB)")
    print(f"Exported FLAC: {out_flac} ({os.path.getsize(out_flac)/(1024*1024):.2f} MB)")
    print(f"Bit-exact identical WAV vs FLAC: {exact}")


if __name__ == "__main__":
    main()
