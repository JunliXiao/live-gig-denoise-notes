import os
import numpy as np
import soundfile as sf
import librosa

STEMS_DIR = os.path.abspath(os.path.join("output", "stems"))
EXP_DIR = os.path.abspath(os.path.join("output", "exp_2m30_3m00"))
os.makedirs(EXP_DIR, exist_ok=True)


def main():
    raw, sr = sf.read(os.path.join(STEMS_DIR, "00_raw.wav"), always_2d=True, dtype="float32")
    crowd_ref, _ = sf.read(os.path.join(STEMS_DIR, "01_removed_crowd.wav"), always_2d=True, dtype="float32")
    voc_ref, _ = sf.read(os.path.join(STEMS_DIR, "03_vocals.wav"), always_2d=True, dtype="float32")
    inst_ref, _ = sf.read(os.path.join(STEMS_DIR, "03_instrumental.wav"), always_2d=True, dtype="float32")

    L = min(len(raw), len(crowd_ref), len(voc_ref), len(inst_ref))
    raw, crowd_ref, voc_ref, inst_ref = raw[:L], crowd_ref[:L], voc_ref[:L], inst_ref[:L]

    n_fft, hop = 2048, 512
    Xl = librosa.stft(raw[:, 0], n_fft=n_fft, hop_length=hop)
    Xr = librosa.stft(raw[:, 1], n_fft=n_fft, hop_length=hop)
    X = np.stack([Xl, Xr], axis=0)  # (2, F, T)
    F, T = Xl.shape
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    times = librosa.frames_to_time(np.arange(T), sr=sr, hop_length=hop)

    # Oracle magnitude maps from AI stems (used ONLY to label which TF bins in 00_raw are stage vs crowd)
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
    # Local window around 2:30-3:00 (use 110s-210s for stage steering so phone orientation matches 2:30-3:00)
    local_t = (times >= 110.0) & (times <= 210.0)

    # Masks:
    # 1) Stage target bins (high stage energy, very low crowd, non-interlude, local window)
    w_stage = (Ms > 8.0 * Mc) & (Ms > np.percentile(Ms, 75)) & (~interlude_t[None, :]) & local_t[None, :]
    # 2) Pure Vocal bins (to check if vocals and instrumental share same PA steering direction)
    w_voc = (Mv > 2.5 * Mi) & (Mv > 8.0 * Mc) & (~interlude_t[None, :]) & local_t[None, :]
    w_inst = (Mi > 2.5 * Mv) & (Mi > 8.0 * Mc) & (~interlude_t[None, :]) & local_t[None, :]
    # 3) Audience chatter bins: interlude vocal chatter + strong removed crowd bins across song
    w_crowd = (
        ((Mc > 0.5 * Ms) & (Mc > np.percentile(Mc, 85)))
        | ((Mv > 0.35 * Mi) & interlude_t[None, :] & (Mv > np.percentile(Mv[:, interlude_t], 75)))
    )

    print(f"TF bins -> stage(local): {w_stage.sum()}, voc: {w_voc.sum()}, inst: {w_inst.sum()}, crowd: {w_crowd.sum()}")

    # Per-frequency-bin spatial covariance estimation R_s(f), R_v(f), R_i(f), R_n(f)
    Rs = np.zeros((F, 2, 2), dtype=np.complex128)
    Rv = np.zeros((F, 2, 2), dtype=np.complex128)
    Ri = np.zeros((F, 2, 2), dtype=np.complex128)
    Rn = np.zeros((F, 2, 2), dtype=np.complex128)

    w_mvdr = np.zeros((F, 2), dtype=np.complex128)
    w_antistage = np.zeros((F, 2), dtype=np.complex128)
    a_stage = np.zeros((F, 2), dtype=np.complex128)
    a_crowd = np.zeros((F, 2), dtype=np.complex128)
    mvdr_gain_db = np.zeros(F, dtype=np.float64)
    voc_inst_cos = np.zeros(F, dtype=np.float64)
    stage_crowd_cos = np.zeros(F, dtype=np.float64)

    def cov_from_mask(f_idx, mask_f):
        idx = np.where(mask_f)[0]
        if len(idx) < 5:
            return np.eye(2, dtype=np.complex128) * 1e-6
        xf = X[:, f_idx, idx]  # (2, N)
        return (xf @ xf.conj().T) / len(idx)

    w_mono = np.array([0.5, 0.5], dtype=np.complex128)

    for f in range(F):
        Rs[f] = cov_from_mask(f, w_stage[f])
        Rv[f] = cov_from_mask(f, w_voc[f])
        Ri[f] = cov_from_mask(f, w_inst[f])
        Rn[f] = cov_from_mask(f, w_crowd[f])

        # Principal steering vectors (unit norm)
        _, vs = np.linalg.eigh(Rs[f])
        a_s = vs[:, -1]
        a_s = a_s / (np.linalg.norm(a_s) + 1e-12)
        # Align phase so channel 0 is real positive
        a_s *= np.exp(-1j * np.angle(a_s[0]))
        a_stage[f] = a_s

        _, vv = np.linalg.eigh(Rv[f])
        a_v = vv[:, -1]
        _, vi = np.linalg.eigh(Ri[f])
        a_i = vi[:, -1]
        voc_inst_cos[f] = abs(np.vdot(a_v, a_i))

        _, vn = np.linalg.eigh(Rn[f])
        a_c = vn[:, -1]
        a_c = a_c / (np.linalg.norm(a_c) + 1e-12)
        a_c *= np.exp(-1j * np.angle(a_c[0]))
        a_crowd[f] = a_c
        stage_crowd_cos[f] = abs(np.vdot(a_s, a_c))

        # Regularized MVDR beamformer pointing at Stage (using diagonal loading 5% to prevent noise amplification)
        Rn_reg = Rn[f] + 0.05 * np.trace(Rn[f]).real * np.eye(2)
        Rn_inv = np.linalg.inv(Rn_reg)
        num = Rn_inv @ a_s
        den = np.vdot(a_s, num)
        w = num / (den + 1e-12)
        # Normalize weight so stage gain matches mono reference (w^H a_s = w_mono^H a_s)
        ref_gain = np.vdot(w_mono, a_s)
        w_mvdr[f] = w * np.abs(ref_gain)

        # Anti-stage null beamformer: orthogonal to a_s (cancels stage PA, reveals spatial residual)
        a_orth = np.array([-np.conj(a_s[1]), np.conj(a_s[0])], dtype=np.complex128)
        w_antistage[f] = a_orth

        # Theoretical per-bin SNR improvement of MVDR over mono sum
        snr_mvdr = float(np.real(np.vdot(w, Rs[f] @ w)) / (np.real(np.vdot(w, Rn[f] @ w)) + 1e-18))
        snr_mono = float(np.real(np.vdot(w_mono, Rs[f] @ w_mono)) / (np.real(np.vdot(w_mono, Rn[f] @ w_mono)) + 1e-18))
        mvdr_gain_db[f] = 10.0 * np.log10((snr_mvdr + 1e-12) / (snr_mono + 1e-12))

    # Print band-by-band spatial report
    print("\n=== Per-Bin Spatial Separability Report (00_raw.wav, local 110-210s) ===")
    print("Band         | Stage ILD / IPD    | Crowd ILD / IPD    | |<v,i>| | |<s,c>| | Mean MVDR Gain | p90 Gain")
    for fl, fh in [(150, 400), (400, 800), (800, 1500), (1500, 3000), (3000, 6000)]:
        fb = (freqs >= fl) & (freqs < fh)
        st_ild = np.median(20 * np.log10((np.abs(a_stage[fb, 0]) + 1e-12) / (np.abs(a_stage[fb, 1]) + 1e-12)))
        st_ipd = np.median(np.degrees(np.angle(a_stage[fb, 0] * np.conj(a_stage[fb, 1]))))
        cr_ild = np.median(20 * np.log10((np.abs(a_crowd[fb, 0]) + 1e-12) / (np.abs(a_crowd[fb, 1]) + 1e-12)))
        cr_ipd = np.median(np.degrees(np.angle(a_crowd[fb, 0] * np.conj(a_crowd[fb, 1]))))
        print(
            f"{fl:4d}-{fh:4d} Hz | {st_ild:+5.2f}dB / {st_ipd:+5.1f}° | {cr_ild:+5.2f}dB / {cr_ipd:+5.1f}° "
            f"|  {np.median(voc_inst_cos[fb]):.3f}  |  {np.median(stage_crowd_cos[fb]):.3f}  "
            f"|   {np.mean(mvdr_gain_db[fb]):+5.2f} dB     | {np.percentile(mvdr_gain_db[fb], 90):+5.2f} dB"
        )

    # Apply to 2:30 - 3:00 (150s - 180s) for direct listening!
    t0, t1 = 150.0, 180.0
    s0, s1 = int(t0 * sr), int(t1 * sr)
    raw_seg = raw[s0:s1]
    voc_seg = voc_ref[s0:s1]

    Xl_s = librosa.stft(raw_seg[:, 0], n_fft=n_fft, hop_length=hop)
    Xr_s = librosa.stft(raw_seg[:, 1], n_fft=n_fft, hop_length=hop)
    X_s = np.stack([Xl_s, Xr_s], axis=0)  # (2, F, Ts)

    # 1) MVDR on raw 2:30-3:00
    Y_mvdr = np.einsum("fc,cft->ft", np.conj(w_mvdr), X_s)
    y_mvdr = librosa.istft(Y_mvdr, hop_length=hop, length=len(raw_seg)).astype(np.float32)
    y_mono = np.mean(raw_seg, axis=1).astype(np.float32)

    # 2) Anti-stage null beamformer on raw 2:30-3:00 (should cancel stage PA, revealing off-axis crowd!)
    Y_anti = np.einsum("fc,cft->ft", np.conj(w_antistage), X_s)
    y_anti = librosa.istft(Y_anti, hop_length=hop, length=len(raw_seg)).astype(np.float32)

    # 3) Raw-phase Spatial Soft Mask applied to 03_vocals (2:30-3:00)!
    # For each (f, t) in 00_raw: compare energy along Stage steering vector a_s vs orthogonal (off-stage) component!
    # Also compute ratio of |Y_mvdr| / |Y_mono| or spatial cosine similarity |<x(f,t), a_s(f)>|^2 / ||x(f,t)||^2
    proj_stage = np.abs(np.einsum("fc,cft->ft", np.conj(a_stage), X_s)) ** 2
    proj_orth = np.abs(np.einsum("fc,cft->ft", np.conj(w_antistage), X_s)) ** 2
    # Local 3x3 smoothed spatial stage-dominance ratio in [0, 1]
    from scipy.ndimage import uniform_filter
    p_s_sm = uniform_filter(proj_stage, size=(3, 5))
    p_o_sm = uniform_filter(proj_orth, size=(3, 5))
    cos2_stage = p_s_sm / (p_s_sm + p_o_sm + 1e-12)  # 1.0 = exact stage direction, <0.85 = off-axis chatter!

    # Smooth spatial soft mask: full 1.0 when cos2 >= 0.90, smoothly attenuates up to -12 dB when cos2 drops <= 0.65
    norm_score = np.clip((cos2_stage - 0.65) / (0.90 - 0.65), 0.0, 1.0)
    mask_db = -12.0 * (1.0 - norm_score)
    spatial_mask = (10.0 ** (mask_db / 20.0)).astype(np.float32)

    voc_masked = np.zeros_like(voc_seg)
    for ch in range(2):
        Zv = librosa.stft(voc_seg[:, ch], n_fft=n_fft, hop_length=hop)
        voc_masked[:, ch] = librosa.istft(Zv * spatial_mask, hop_length=hop, length=len(voc_seg)).astype(np.float32)

    # Save outputs
    sf.write(os.path.join(EXP_DIR, "expD_raw_mono_ref_2m30_3m00.wav"), y_mono, sr, subtype="PCM_24")
    sf.write(os.path.join(EXP_DIR, "expD_mvdr_on_raw_2m30_3m00.wav"), np.clip(y_mvdr, -0.98, 0.98), sr, subtype="PCM_24")
    sf.write(os.path.join(EXP_DIR, "expD_antistage_null_2m30_3m00.wav"), np.clip(y_anti, -0.98, 0.98), sr, subtype="PCM_24")
    sf.write(os.path.join(EXP_DIR, "expD_vocals_spatial_masked_2m30_3m00.wav"), np.clip(voc_masked, -0.98, 0.98), sr, subtype="PCM_24")

    # Quick stats on attenuation achieved in interlude vs singing
    db = lambda a: 20 * np.log10(float(np.sqrt(np.mean(a ** 2))) + 1e-12)
    print("\n=== Exported Spatial Test Clips (2:30-3:00) ===")
    print(f"  raw_mono_ref            : rms {db(y_mono):6.2f} dB")
    print(f"  mvdr_on_raw             : rms {db(y_mvdr):6.2f} dB")
    print(f"  antistage_null (crowd?) : rms {db(y_anti):6.2f} dB (stage rejected by {db(y_mono)-db(y_anti):.1f} dB)")
    print(f"  00_vocals (before mask) : rms {db(voc_seg):6.2f} dB")
    print(f"  vocals_spatial_masked   : rms {db(voc_masked):6.2f} dB (mean mask atten: {np.mean(mask_db):.2f} dB, p10: {np.percentile(mask_db,10):.2f} dB)")


if __name__ == "__main__":
    main()
