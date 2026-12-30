import os
import numpy as np
import soundfile as sf
import librosa
import noisereduce as nr
import pyloudnorm as pyln
from scipy.ndimage import binary_closing, binary_dilation, label, gaussian_filter1d
from pedalboard import (
    Pedalboard,
    HighpassFilter,
    PeakFilter,
    HighShelfFilter,
    Compressor,
)

STEMS_DIR = os.path.abspath(os.path.join("output", "stems"))
OUT_DIR = os.path.abspath("output")


def to_channel_first(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.T, dtype=np.float32)


def to_samples_first(x: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(x.T, dtype=np.float32)


def build_svad_envelope(
    audio: np.ndarray,
    sr: int,
    seed_h_db: float = -27.5,
    seed_h_ratio: float = 0.85,
    seed_max_flat: float = 0.0035,
    min_seed_sec: float = 0.22,
    grow_db: float = -37.0,
    bridge_gap_sec: float = 0.28,
    pad_pre_sec: float = 0.07,
    pad_post_sec: float = 0.14,
    floor_db: float = -48.0,
    verbose_label: str = "",
):
    """
    Offline Non-Causal Singing-Voice Activity Detector (SVAD) with hysteresis:
    - Uses harmonic-only RMS + harmonic ratio + low spectral flatness + minimum sustained duration
      so short first-syllable chatter bursts NEVER open the gate.
    - Grows validated singing regions outward to preserve soft onsets, consonants, and note tails.
    """
    # High-pass before analysis so low rumble doesn't affect detection
    hp = Pedalboard([HighpassFilter(cutoff_frequency_hz=95.0)])
    audio_hp = to_samples_first(hp(to_channel_first(audio), sr))
    mono = np.mean(audio_hp, axis=1)

    sr16 = 16000
    hop = 160  # 10 ms per frame
    frame_dt = hop / sr16
    y16 = librosa.resample(mono, orig_sr=sr, target_sr=sr16)

    S = librosa.stft(y16, n_fft=1024, hop_length=hop)
    mag = np.abs(S)
    H, _ = librosa.decompose.hpss(mag, margin=2.0)

    rms = librosa.feature.rms(S=mag, frame_length=1024)[0]
    rms_h = librosa.feature.rms(S=H, frame_length=1024)[0]
    rms_db = 20 * np.log10(rms + 1e-12)
    rms_h_db = 20 * np.log10(rms_h + 1e-12)
    h_ratio = rms_h / (rms + 1e-12)
    flat = librosa.feature.spectral_flatness(S=mag)[0]
    n_frames = len(rms_db)

    # Step 1: High-confidence singing seed frames
    raw_seed = (
        (rms_h_db > seed_h_db)
        & (h_ratio > seed_h_ratio)
        & (flat < seed_max_flat)
    )
    # Close tiny <= 60ms consonant dips within a single word
    seed_closed = binary_closing(raw_seed, iterations=3)

    # Step 2: Reject short isolated spikes (< min_seed_sec)
    labeled, n_comp = label(seed_closed)
    min_frames = int(round(min_seed_sec / frame_dt))
    valid_seed = np.zeros(n_frames, dtype=bool)
    kept_seeds = []
    rejected_seeds = []
    for cid in range(1, n_comp + 1):
        idx = np.where(labeled == cid)[0]
        dur = len(idx) * frame_dt
        pk = float(np.max(rms_db[idx]))
        if len(idx) >= min_frames:
            valid_seed[idx] = True
            kept_seeds.append((idx[0] * frame_dt, idx[-1] * frame_dt, dur, pk))
        else:
            rejected_seeds.append((idx[0] * frame_dt, idx[-1] * frame_dt, dur, pk))

    # Step 3: Hysteresis region growing into connected frames > grow_db
    # Only connected components of (rms_db > grow_db) that contain at least one valid_seed survive!
    grow_candidates = (rms_db > grow_db) | valid_seed
    # Allow tiny 30ms dips during grow
    grow_candidates = binary_closing(grow_candidates, iterations=2)
    g_lab, g_n = label(grow_candidates)
    active = np.zeros(n_frames, dtype=bool)
    for cid in range(1, g_n + 1):
        mask_c = g_lab == cid
        if np.any(valid_seed & mask_c):
            active |= mask_c

    # Step 4: Bridge short natural pauses between singing phrases
    bridge_frames = int(round(bridge_gap_sec / frame_dt))
    if bridge_frames > 0:
        active = binary_closing(active, structure=np.ones(bridge_frames + 1, dtype=bool))

    # Step 5: Asymmetric padding (pad_pre_sec before onset, pad_post_sec after release)
    pre_f = int(round(pad_pre_sec / frame_dt))
    post_f = int(round(pad_post_sec / frame_dt))
    padded = active.copy()
    if pre_f > 0:
        for shift in range(1, pre_f + 1):
            padded[:-shift] |= active[shift:]
    if post_f > 0:
        for shift in range(1, post_f + 1):
            padded[shift:] |= active[:-shift]

    # Step 6: Convert boolean mask to smooth gain curve (zero clicks/pops)
    floor_lin = 10.0 ** (floor_db / 20.0)
    gain_frames = np.where(padded, 1.0, floor_lin).astype(np.float32)

    # Asymmetric smoothing: fast-ish smooth rise (~25ms), gentle musical release (~60ms)
    # Use Gaussian smoothing on dB domain for perceptually linear fades
    gain_db = 20.0 * np.log10(gain_frames + 1e-12)
    gain_db_smooth = gaussian_filter1d(gain_db, sigma=2.5)  # sigma=25ms -> ~60ms smooth transition
    gain_smooth = (10.0 ** (gain_db_smooth / 20.0)).astype(np.float32)

    # Upsample frame gain curve to audio sample rate
    frame_times = np.arange(n_frames) * frame_dt
    sample_times = np.arange(len(audio)) / sr
    env = np.interp(sample_times, frame_times, gain_smooth).astype(np.float32)

    # Diagnostics
    p_lab, p_n = label(padded)
    print(f"\n=== SVAD Report [{verbose_label}] ===")
    print(f"  Seed threshold: H_rms > {seed_h_db} dB, H_ratio > {seed_h_ratio}, min_dur >= {min_seed_sec}s, floor {floor_db} dB")
    print(f"  Kept seed islands: {len(kept_seeds)} | Rejected short blips: {len(rejected_seeds)}")
    print(f"  Final merged singing phrases: {p_n} | Active time: {np.mean(padded)*100:.1f}% ({np.sum(padded)*frame_dt:.1f}s / {len(audio)/sr:.1f}s)")

    # Check non-singing zones specifically (0-24s, 115-125s, 193-200s, 250-267s)
    for zname, t0, t1 in [("Intro 0-24s", 0, 24), ("Interlude1 115-125s", 115, 125), ("Interlude2 193-200s", 193, 200), ("Outro 250-267s", 250, 267)]:
        i0, i1 = int(t0 / frame_dt), min(n_frames, int(t1 / frame_dt))
        act_s = np.sum(padded[i0:i1]) * frame_dt
        print(f"  Zone {zname:20s}: active {act_s:4.2f}s (max gain {20*np.log10(np.max(gain_smooth[i0:i1])+1e-12):6.1f} dB)")

    return env


def process_vocal_variant(vocals: np.ndarray, sr: int, tag: str, **svad_kwargs):
    # 1. Gentle stationary cleanup first
    vocals_dn = np.zeros_like(vocals, dtype=np.float32)
    for ch in range(vocals.shape[1]):
        vocals_dn[:, ch] = nr.reduce_noise(
            y=vocals[:, ch],
            sr=sr,
            stationary=True,
            prop_decrease=0.35,
            freq_mask_smooth_hz=500.0,
            time_mask_smooth_ms=64.0,
        )

    # 2. Compute offline non-causal SVAD envelope
    env = build_svad_envelope(vocals_dn, sr, verbose_label=tag, **svad_kwargs)
    vocals_gated = vocals_dn * env[:, None]

    # 3. Clean vocal EQ + gentle compression (AFTER SVAD so silent pauses stay whisper-quiet!)
    vocal_board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=95.0),
        PeakFilter(cutoff_frequency_hz=280.0, gain_db=-1.5, q=1.0),
        PeakFilter(cutoff_frequency_hz=3200.0, gain_db=2.0, q=0.9),
        HighShelfFilter(cutoff_frequency_hz=8500.0, gain_db=1.5, q=0.7),
        Compressor(threshold_db=-20.0, ratio=2.2, attack_ms=15.0, release_ms=150.0),
    ])
    vocals_proc = to_samples_first(vocal_board(to_channel_first(vocals_gated), sr))

    # Match to -16.5 LUFS (same level as 04_vocals_dsp.wav for fair A/B comparison!)
    cur = pyln.Meter(sr).integrated_loudness(vocals_proc.astype(np.float64))
    vocals_bal = (vocals_proc * (10.0 ** ((-16.5 - cur) / 20.0))).astype(np.float32)

    out_path = os.path.join(STEMS_DIR, f"04_vocals_{tag}.wav")
    sf.write(out_path, vocals_bal, sr, subtype="PCM_24")

    # Measure intro vs song RMS
    intro_db = 20 * np.log10(float(np.sqrt(np.mean(vocals_bal[int(5*sr):int(15*sr)]**2))) + 1e-12)
    inter1_db = 20 * np.log10(float(np.sqrt(np.mean(vocals_bal[int(116*sr):int(124*sr)]**2))) + 1e-12)
    inter2_db = 20 * np.log10(float(np.sqrt(np.mean(vocals_bal[int(194*sr):int(199*sr)]**2))) + 1e-12)
    song_db = 20 * np.log10(float(np.sqrt(np.mean(vocals_bal[int(25*sr):int(240*sr)]**2))) + 1e-12)
    print(f"  Saved: {out_path}")
    print(f"  RMS -> Intro(5-15s): {intro_db:.1f} dB | Interlude1: {inter1_db:.1f} dB | Interlude2: {inter2_db:.1f} dB | Song: {song_db:.1f} dB")


def main():
    vocals, sr = sf.read(os.path.join(STEMS_DIR, "03_vocals.wav"), always_2d=True, dtype="float32")

    # Variant A: Balanced SVAD (protects even very soft phrases, eliminates short chatter blips)
    process_vocal_variant(
        vocals, sr,
        tag="v3_svad_balanced",
        seed_h_db=-27.5,
        seed_h_ratio=0.85,
        seed_max_flat=0.0035,
        min_seed_sec=0.22,
        grow_db=-37.0,
        bridge_gap_sec=0.28,
        pad_pre_sec=0.07,
        pad_post_sec=0.14,
        floor_db=-48.0,
    )

    # Variant B: Gentle SVAD (lower harmonic seed & wider phrase bridging to guarantee zero clipped soft lyrics)
    process_vocal_variant(
        vocals, sr,
        tag="v3_svad_gentle",
        seed_h_db=-30.0,
        seed_h_ratio=0.84,
        seed_max_flat=0.0040,
        min_seed_sec=0.18,
        grow_db=-40.0,
        bridge_gap_sec=0.45,
        pad_pre_sec=0.10,
        pad_post_sec=0.22,
        floor_db=-45.0,
    )


if __name__ == "__main__":
    main()
