"""
Raw-phase spatial soft mask.

Estimate the direction of the stage PA from the untouched stereo recording (AI separation does not
preserve inter-channel phase reliably), then gently attenuate off-axis time-frequency bins in the
separated vocal stem. Assumes the phone stayed roughly still within each estimation window.
"""

import librosa
import numpy as np
from scipy.ndimage import uniform_filter

N_FFT, HOP = 2048, 512


def _stft_mag(x: np.ndarray) -> np.ndarray:
    return np.abs(librosa.stft(np.mean(x, axis=1), n_fft=N_FFT, hop_length=HOP))


def _in_windows(times: np.ndarray, windows: list) -> np.ndarray:
    sel = np.zeros(len(times), dtype=bool)
    for t0, t1 in windows:
        sel |= (times >= t0) & (times <= t1)
    return sel


def apply_spatial_mask(raw, vocals, instrumental, crowd, sr: int, cfg: dict) -> np.ndarray:
    """All inputs are (samples, 2) arrays of equal length. cfg is the `spatial` section of the config."""
    X = np.stack([librosa.stft(raw[:, ch], n_fft=N_FFT, hop_length=HOP) for ch in range(2)], axis=0)
    F, T = X.shape[1:]
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)
    times = librosa.frames_to_time(np.arange(T), sr=sr, hop_length=HOP)

    Mc = _stft_mag(crowd)
    Ms = _stft_mag(vocals) + _stft_mag(instrumental)

    # Only trust bins inside known music sections that are loud and clearly not crowd.
    main_windows = cfg.get("main_windows") or []
    if not main_windows:
        raise ValueError("config `spatial.main_windows` is empty; specify at least one [start, end] music window.")
    main_t = _in_windows(times, main_windows)
    if not np.any(main_t):
        raise ValueError(
            f"config `spatial.main_windows` ({main_windows}) does not overlap the audio duration "
            f"(0.0–{times[-1]:.1f}s). Update the timestamps in your config."
        )
    loud = Ms > np.percentile(Ms[:, main_t], 75)
    stage = (Ms > 10.0 * Mc) & loud
    w_main = stage & main_t[None, :]

    def steering(mask, fallback=None):
        a = np.zeros((F, 2), dtype=np.complex128)
        orth = np.zeros((F, 2), dtype=np.complex128)
        for f in range(F):
            idx = np.where(mask[f])[0]
            if len(idx) < 20:
                v = fallback[f] if fallback is not None else np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
            else:
                xf = X[:, f, idx]
                _, vecs = np.linalg.eigh((xf @ xf.conj().T) / len(idx))
                v = vecs[:, -1]
                v = v / (np.linalg.norm(v) + 1e-12)
                v *= np.exp(-1j * np.angle(v[0]))
            a[f] = v
            orth[f] = np.array([-np.conj(v[1]), np.conj(v[0])], dtype=np.complex128)
        return a, orth

    def on_axis_ratio(a, orth):
        p_s = uniform_filter(np.abs(np.einsum("fc,cft->ft", np.conj(a), X)) ** 2, size=(3, 5))
        p_o = uniform_filter(np.abs(np.einsum("fc,cft->ft", np.conj(orth), X)) ** 2, size=(3, 5))
        return p_s / (p_s + p_o + 1e-12)

    a_main, orth_main = steering(w_main)

    # Optionally estimate a second steering vector for the ending and cross-fade into it.
    tail_window = cfg.get("tail_window")
    tail_blend = cfg.get("tail_blend")
    if tail_window and tail_blend:
        tail_t = _in_windows(times, [tail_window])
        w_tail = stage & tail_t[None, :]
        a_tail, orth_tail = steering(w_tail, fallback=a_main)
        start, length = tail_blend
        blend = np.clip((times - start) / max(float(length), 1e-6), 0.0, 1.0)
        blend = 0.5 * (1.0 - np.cos(np.pi * blend))
        ratio = (
            (1.0 - blend[None, :]) * on_axis_ratio(a_main, orth_main)
            + blend[None, :] * on_axis_ratio(a_tail, orth_tail)
        ).astype(np.float32)
        tail_bins = int(w_tail.sum())
    else:
        ratio = on_axis_ratio(a_main, orth_main).astype(np.float32)
        tail_bins = 0

    # Limit to the band where the phone's two mics still carry usable spatial cues (~250-2500 Hz).
    band = (np.clip((freqs - 180.0) / 100.0, 0.0, 1.0) * np.clip((3000.0 - freqs) / 800.0, 0.0, 1.0))
    band = band.astype(np.float32)[:, None]

    score = np.clip((ratio - 0.65) / (0.90 - 0.65), 0.0, 1.0)
    mask_db = float(cfg.get("max_atten_db", -12.0)) * (1.0 - score) * band
    mask = (10.0 ** (mask_db / 20.0)).astype(np.float32)

    out = np.zeros_like(vocals, dtype=np.float32)
    for ch in range(2):
        Z = librosa.stft(vocals[:, ch], n_fft=N_FFT, hop_length=HOP)
        out[:, ch] = librosa.istft(Z * mask, hop_length=HOP, length=len(vocals)).astype(np.float32)

    in_band = (freqs >= 300) & (freqs <= 2200)
    print(
        f"Spatial mask: main bins {int(w_main.sum())}, tail bins {tail_bins}, "
        f"in-band mean attenuation {np.mean(mask_db[in_band]):.2f} dB",
        flush=True,
    )
    return out
