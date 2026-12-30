"""Small audio helpers shared by the pipeline scripts."""

import os
import shutil
import sys

import librosa
import noisereduce as nr
import numpy as np
import pyloudnorm as pyln


def db(x: np.ndarray) -> float:
    """RMS level in dBFS."""
    return 20 * np.log10(float(np.sqrt(np.mean(x ** 2))) + 1e-12)


def peak_db(x: np.ndarray) -> float:
    return 20 * np.log10(float(np.max(np.abs(x))) + 1e-12)


def cosine_ramp(n: int, start: float, end: float) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=np.float32)
    t = np.linspace(0.0, np.pi, n, dtype=np.float32)
    w = 0.5 * (1.0 - np.cos(t))
    return start + (end - start) * w


def resample_stereo(audio: np.ndarray, orig_sr: int, target_sr: int, target_len: int | None = None) -> np.ndarray:
    """soxr_vhq resampling of a (samples, channels) array, optionally trimmed/padded to target_len."""
    out = np.stack(
        [
            librosa.resample(audio[:, ch], orig_sr=orig_sr, target_sr=target_sr, res_type="soxr_vhq")
            for ch in range(audio.shape[1])
        ],
        axis=1,
    ).astype(np.float32)
    if target_len is not None:
        if len(out) > target_len:
            out = out[:target_len]
        elif len(out) < target_len:
            out = np.pad(out, ((0, target_len - len(out)), (0, 0)))
    return out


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
    cur = pyln.Meter(sr).integrated_loudness(audio.astype(np.float64))
    gain = 10.0 ** ((target_lufs - cur) / 20.0)
    return (audio * gain).astype(np.float32)


def apply_board(board, audio: np.ndarray, sr: int) -> np.ndarray:
    """Run a pedalboard chain on a (samples, channels) array."""
    channel_first = np.ascontiguousarray(audio.T, dtype=np.float32)
    return np.ascontiguousarray(board(channel_first, sr).T, dtype=np.float32)


def find_ffmpeg() -> str:
    """Return an ffmpeg executable, also looking next to the running Python (virtualenv Scripts/bin)."""
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("ffmpeg not found. Install it and make sure it is on PATH.")
    return exe
