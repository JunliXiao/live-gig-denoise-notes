"""
Optional hand-targeted repairs on a stem. All coordinates come from the config and are specific to
one recording: look at your own spectrogram first, and do not reuse them after changing upstream stages.
"""

import librosa
import numpy as np

from dsp import cosine_ramp

N_FFT, HOP = 2048, 256


def _time_weight(times, t0, t1, fade):
    w = np.zeros(len(times), dtype=np.float32)
    for i, t in enumerate(times):
        if t0 <= t <= t1:
            w[i] = 1.0
        elif t0 - fade < t < t0:
            w[i] = 0.5 * (1.0 - np.cos(np.pi * (t - (t0 - fade)) / fade))
        elif t1 < t < t1 + fade:
            w[i] = 0.5 * (1.0 + np.cos(np.pi * (t - t1) / fade))
    return w


def repair(audio: np.ndarray, sr: int, cfg: dict) -> np.ndarray:
    """cfg is the `repair` section of the config."""
    out = audio.copy()

    # 1) Mute transients that sit inside otherwise silent gaps: [fade_out_start, zero_start, zero_end, fade_in_end]
    for points in cfg.get("mutes", []):
        i0, i1, i2, i3 = (int(round(t * sr)) for t in points)
        env = np.ones(i3 - i0, dtype=np.float32)
        env[: i1 - i0] = cosine_ramp(i1 - i0, 1.0, 0.0)
        env[i1 - i0 : i2 - i0] = 0.0
        env[i2 - i0 :] = cosine_ramp(i3 - i2, 0.0, 1.0)
        out[i0:i3] *= env[:, None]

    # 2) STFT-domain repair inside one segment
    spec = cfg.get("spectral")
    if not spec:
        return out
    t_start, t_end = spec["segment"]
    s0, s1 = int(round(t_start * sr)), int(round(t_end * sr))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=N_FFT)

    for ch in range(out.shape[1]):
        seg = out[s0:s1, ch]
        Z = librosa.stft(seg, n_fft=N_FFT, hop_length=HOP)
        mag, phase = np.abs(Z), np.angle(Z)
        harmonic, _ = librosa.decompose.hpss(mag, margin=2.5)
        times = t_start + librosa.frames_to_time(np.arange(Z.shape[1]), sr=sr, hop_length=HOP)
        clean = mag.copy()

        # Clicks: keep only the harmonic (horizontal) part above ~200 Hz
        for c0, c1 in spec.get("clicks", []):
            w_f = np.clip((freqs - 200.0) / 150.0, 0.0, 1.0)[:, None]
            blend = w_f * _time_weight(times, c0, c1, 0.025)[None, :]
            clean = (1.0 - blend) * clean + blend * harmonic

        # Noise clouds above the musical content: [t0, t1, f_lo, f_hi, gain_db, fade_s]
        for t0, t1, f_lo, f_hi, gain_db, fade in spec.get("attenuate", []):
            wf = np.clip((freqs - f_lo) / max(1.0, (f_hi - f_lo)), 0.0, 1.0)[:, None]
            wt = _time_weight(times, t0, t1, fade)
            clean = clean * (10.0 ** (gain_db * (wf * wt[None, :]) / 20.0))

        fixed = librosa.istft(clean * np.exp(1j * phase), hop_length=HOP, length=len(seg)).astype(np.float32)
        xf = int(round(0.05 * sr))
        edge = np.ones(len(seg), dtype=np.float32)
        edge[:xf] = cosine_ramp(xf, 0.0, 1.0)
        edge[-xf:] = cosine_ramp(xf, 1.0, 0.0)
        out[s0:s1, ch] = (1.0 - edge) * seg + edge * fixed

    return out
