import os
import time
import shutil
import logging
import numpy as np
import soundfile as sf
import librosa
from scipy.ndimage import uniform_filter

venv_scripts = os.path.abspath(os.path.join(".venv", "Scripts"))
os.environ["PATH"] = venv_scripts + os.pathsep + os.environ.get("PATH", "")

from audio_separator.separator import Separator

MODEL_DIR = os.path.abspath(".models")
STEMS_DIR = os.path.abspath(os.path.join("output", "stems"))
EXP_DIR = os.path.abspath(os.path.join("output", "exp_2m30_3m00"))
os.makedirs(EXP_DIR, exist_ok=True)


def resample_stereo(audio: np.ndarray, orig_sr: int, target_sr: int, target_len: int | None = None) -> np.ndarray:
    """High-quality soxr_vhq stereo resampling."""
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


def stats(path: str) -> str:
    d, sr = sf.read(path, always_2d=True, dtype="float32")
    rms = 20 * np.log10(float(np.sqrt(np.mean(d ** 2))) + 1e-12)
    pk = 20 * np.log10(float(np.max(np.abs(d))) + 1e-12)
    return f"{len(d)/sr:.2f}s | {sr}Hz | rms {rms:.2f} dB | pk {pk:.2f} dB"


def run_stage_44k(stage_name: str, model_file: str, inp_44k: str, primary_kw: str, out_primary_44k: str, out_secondary_44k: str):
    tmp_dir = os.path.join(EXP_DIR, f"_tmp_{stage_name}")
    os.makedirs(tmp_dir, exist_ok=True)
    print(f"\n=== [{stage_name}] Model: {model_file} (native 44100 Hz) ===", flush=True)
    t0 = time.time()
    sep = Separator(
        log_level=logging.INFO,
        model_file_dir=MODEL_DIR,
        output_dir=tmp_dir,
        output_format="WAV",
        sample_rate=44100,
        use_soundfile=True,
        normalization_threshold=0.98,
        amplification_threshold=0.0,
        mdxc_params={
            "segment_size": 256,
            "override_model_segment_size": False,
            "batch_size": 1,
            "overlap": 2,
            "pitch_shift": 0,
        },
    )
    sep.load_model(model_file)
    outs = sep.separate(inp_44k)
    print(f"[{stage_name}] Finished in {time.time()-t0:.1f}s: {outs}", flush=True)

    p_dst = os.path.join(EXP_DIR, out_primary_44k)
    s_dst = os.path.join(EXP_DIR, out_secondary_44k)
    for f in outs:
        src = f if os.path.isabs(f) else os.path.join(tmp_dir, f)
        low = os.path.basename(src).lower()
        dst = p_dst if f"({primary_kw})" in low else s_dst
        shutil.move(src, dst)
        print(f"  -> {os.path.basename(dst)}: {stats(dst)}", flush=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return p_dst, s_dst


def apply_raw_spatial_mask_30s(voc_48k: np.ndarray, sr: int = 48000) -> np.ndarray:
    """Apply the exact same 00_raw.wav local (110-210s) spatial soft mask used in expD."""
    raw, sr_r = sf.read(os.path.join(STEMS_DIR, "00_raw.wav"), always_2d=True, dtype="float32")
    crowd_ref, _ = sf.read(os.path.join(STEMS_DIR, "01_removed_crowd.wav"), always_2d=True, dtype="float32")
    voc_ref, _ = sf.read(os.path.join(STEMS_DIR, "03_vocals.wav"), always_2d=True, dtype="float32")
    inst_ref, _ = sf.read(os.path.join(STEMS_DIR, "03_instrumental.wav"), always_2d=True, dtype="float32")
    assert sr_r == sr
    L = min(len(raw), len(crowd_ref), len(voc_ref), len(inst_ref))
    raw, crowd_ref, voc_ref, inst_ref = raw[:L], crowd_ref[:L], voc_ref[:L], inst_ref[:L]

    n_fft, hop = 2048, 512
    Xl = librosa.stft(raw[:, 0], n_fft=n_fft, hop_length=hop)
    Xr = librosa.stft(raw[:, 1], n_fft=n_fft, hop_length=hop)
    X = np.stack([Xl, Xr], axis=0)
    F, T = Xl.shape
    times = librosa.frames_to_time(np.arange(T), sr=sr, hop_length=hop)

    Mc = np.abs(librosa.stft(np.mean(crowd_ref, axis=1), n_fft=n_fft, hop_length=hop))
    Mv = np.abs(librosa.stft(np.mean(voc_ref, axis=1), n_fft=n_fft, hop_length=hop))
    Mi = np.abs(librosa.stft(np.mean(inst_ref, axis=1), n_fft=n_fft, hop_length=hop))
    Ms = Mv + Mi

    interlude_t = (
        (times < 15.0)
        | ((times > 115.5) & (times < 124.8))
        | ((times > 193.0) & (times < 200.2))
        | (times > 250.0)
    )
    local_t = (times >= 110.0) & (times <= 210.0)
    w_stage = (Ms > 8.0 * Mc) & (Ms > np.percentile(Ms, 75)) & (~interlude_t[None, :]) & local_t[None, :]

    a_stage = np.zeros((F, 2), dtype=np.complex128)
    w_orth = np.zeros((F, 2), dtype=np.complex128)
    for f in range(F):
        idx = np.where(w_stage[f])[0]
        if len(idx) < 5:
            a_s = np.array([1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0)
        else:
            xf = X[:, f, idx]
            Rs = (xf @ xf.conj().T) / len(idx)
            _, vs = np.linalg.eigh(Rs)
            a_s = vs[:, -1]
            a_s = a_s / (np.linalg.norm(a_s) + 1e-12)
            a_s *= np.exp(-1j * np.angle(a_s[0]))
        a_stage[f] = a_s
        w_orth[f] = np.array([-np.conj(a_s[1]), np.conj(a_s[0])], dtype=np.complex128)

    s0, s1 = int(150.0 * sr), int(180.0 * sr)
    raw_seg = raw[s0:s1]
    X_s = np.stack(
        [
            librosa.stft(raw_seg[:, 0], n_fft=n_fft, hop_length=hop),
            librosa.stft(raw_seg[:, 1], n_fft=n_fft, hop_length=hop),
        ],
        axis=0,
    )
    proj_stage = np.abs(np.einsum("fc,cft->ft", np.conj(a_stage), X_s)) ** 2
    proj_orth = np.abs(np.einsum("fc,cft->ft", np.conj(w_orth), X_s)) ** 2
    p_s_sm = uniform_filter(proj_stage, size=(3, 5))
    p_o_sm = uniform_filter(proj_orth, size=(3, 5))
    cos2_stage = p_s_sm / (p_s_sm + p_o_sm + 1e-12)

    norm_score = np.clip((cos2_stage - 0.65) / (0.90 - 0.65), 0.0, 1.0)
    mask_db = -12.0 * (1.0 - norm_score)
    spatial_mask = (10.0 ** (mask_db / 20.0)).astype(np.float32)

    out = np.zeros_like(voc_48k)
    for ch in range(2):
        Zv = librosa.stft(voc_48k[:, ch], n_fft=n_fft, hop_length=hop)
        out[:, ch] = librosa.istft(Zv * spatial_mask, hop_length=hop, length=len(voc_48k)).astype(np.float32)
    return out


def main():
    raw, sr = sf.read(os.path.join(STEMS_DIR, "00_raw.wav"), always_2d=True, dtype="float32")
    assert sr == 48000
    raw_30s_48k = raw[int(150 * sr) : int(180 * sr)]
    target_len_48k = len(raw_30s_48k)

    # Convert 30s raw clip to native 44.1 kHz
    raw_30s_44k = resample_stereo(raw_30s_48k, 48000, 44100)
    inp_44k = os.path.join(EXP_DIR, "_tmp_expE_raw_44k.wav")
    sf.write(inp_44k, raw_30s_44k, 44100, subtype="PCM_24")
    print("Prepared 44.1 kHz 30s raw input:", stats(inp_44k), flush=True)

    # Stage 1: Crowd Removal @ 44.1 kHz
    crowd_44k, nocrowd_44k = run_stage_44k(
        "expE_01_crowd",
        "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
        inp_44k,
        primary_kw="crowd",
        out_primary_44k="_tmp_expE_01_crowd_44k.wav",
        out_secondary_44k="_tmp_expE_01_nocrowd_44k.wav",
    )

    # Stage 2: DeNoise @ 44.1 kHz
    denoised_44k, noise_44k = run_stage_44k(
        "expE_02_denoise",
        "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt",
        nocrowd_44k,
        primary_kw="dry",
        out_primary_44k="_tmp_expE_02_denoised_44k.wav",
        out_secondary_44k="_tmp_expE_02_noise_44k.wav",
    )

    # Stage 3: Vocals / Instrumental @ 44.1 kHz
    vocals_44k, inst_44k = run_stage_44k(
        "expE_03_vocals",
        "vocals_mel_band_roformer.ckpt",
        denoised_44k,
        primary_kw="vocals",
        out_primary_44k="_tmp_expE_03_vocals_44k.wav",
        out_secondary_44k="_tmp_expE_03_inst_44k.wav",
    )

    # Stage 4: Karaoke (Lead vs Backing/Secondary Voices) @ 44.1 kHz on vocals_44k
    karaoke_lead_44k, karaoke_other_44k = run_stage_44k(
        "expE_04_karaoke",
        "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        vocals_44k,
        primary_kw="vocals",
        out_primary_44k="_tmp_expE_04_karaoke_lead_44k.wav",
        out_secondary_44k="_tmp_expE_04_karaoke_other_44k.wav",
    )

    # Resample key outputs back to 48 kHz / 24-bit for exact apples-to-apples comparison
    def save_back_48k(src_44k: str, dst_name: str) -> np.ndarray:
        d44, _ = sf.read(src_44k, always_2d=True, dtype="float32")
        d48 = resample_stereo(d44, 44100, 48000, target_len=target_len_48k)
        dst = os.path.join(EXP_DIR, dst_name)
        sf.write(dst, np.clip(d48, -0.98, 0.98), 48000, subtype="PCM_24")
        print(f"Saved 48k -> {dst_name}: {stats(dst)}", flush=True)
        return d48

    print("\n=== Resampling 44.1k outputs back to 48 kHz & applying raw spatial mask ===", flush=True)
    save_back_48k(crowd_44k, "expE_44k_01_removed_crowd.wav")
    voc_48k = save_back_48k(vocals_44k, "expE_44k_03_vocals.wav")
    save_back_48k(inst_44k, "expE_44k_03_instrumental.wav")
    kar_lead_48k = save_back_48k(karaoke_lead_44k, "expE_44k_04_karaoke_lead.wav")
    save_back_48k(karaoke_other_44k, "expE_44k_04_karaoke_other.wav")

    # Apply exact same 00_raw.wav spatial soft mask to expE_44k_03_vocals
    voc_spatial = apply_raw_spatial_mask_30s(voc_48k, sr=48000)
    dst_sp = os.path.join(EXP_DIR, "expE_44k_vocals_spatial_masked.wav")
    sf.write(dst_sp, np.clip(voc_spatial, -0.98, 0.98), 48000, subtype="PCM_24")
    print(f"Saved 48k -> expE_44k_vocals_spatial_masked.wav: {stats(dst_sp)}", flush=True)

    # Also if karaoke_lead has meaningful energy (RMS > -30 dB), apply spatial mask to it too!
    kar_rms = 20 * np.log10(float(np.sqrt(np.mean(kar_lead_48k ** 2))) + 1e-12)
    if kar_rms > -30.0:
        kar_spatial = apply_raw_spatial_mask_30s(kar_lead_48k, sr=48000)
        dst_ksp = os.path.join(EXP_DIR, "expE_44k_karaoke_lead_spatial_masked.wav")
        sf.write(dst_ksp, np.clip(kar_spatial, -0.98, 0.98), 48000, subtype="PCM_24")
        print(f"Saved 48k -> expE_44k_karaoke_lead_spatial_masked.wav: {stats(dst_ksp)}", flush=True)

    # Clean up temporary 44k intermediate files
    for p in [inp_44k, crowd_44k, nocrowd_44k, denoised_44k, noise_44k, vocals_44k, inst_44k, karaoke_lead_44k, karaoke_other_44k]:
        if os.path.exists(p):
            os.remove(p)

    # Compare removed-crowd energy in 2:30-3:00 between old 48k run vs new 44.1k run!
    old_crowd_full, _ = sf.read(os.path.join(STEMS_DIR, "01_removed_crowd.wav"), always_2d=True, dtype="float32")
    old_crowd_30s = old_crowd_full[int(150 * 48000) : int(180 * 48000)]
    new_crowd_30s, _ = sf.read(os.path.join(EXP_DIR, "expE_44k_01_removed_crowd.wav"), always_2d=True, dtype="float32")
    db = lambda a: 20 * np.log10(float(np.sqrt(np.mean(a ** 2))) + 1e-12)
    print("\n=== Head-to-Head 2:30-3:00 Comparison: Old 48k Bug vs Fixed 44.1k ===")
    print(f"  Removed Crowd RMS : old(48k) {db(old_crowd_30s):.2f} dB  vs  new(44.1k) {db(new_crowd_30s):.2f} dB")
    old_voc_30s, _ = sf.read(os.path.join(EXP_DIR, "00_vocals_2m30_3m00.wav"), always_2d=True, dtype="float32")
    print(f"  Vocals RMS        : old(48k) {db(old_voc_30s):.2f} dB  vs  new(44.1k) {db(voc_48k):.2f} dB")
    print(f"  Karaoke Lead RMS  : old(48k) -38.40 dB  vs  new(44.1k) {kar_rms:.2f} dB")


if __name__ == "__main__":
    main()
