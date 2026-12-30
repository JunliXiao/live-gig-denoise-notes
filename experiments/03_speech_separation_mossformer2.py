import os
import time
import numpy as np
import soundfile as sf
import librosa

os.environ["HF_HOME"] = os.path.abspath(os.path.join(".models", "hf_cache"))
os.environ["HF_HUB_OFFLINE"] = "1"

from clearvoice import ClearVoice

EXP_DIR = os.path.abspath(os.path.join("output", "exp_2m30_3m00"))
inp_48k = os.path.join(EXP_DIR, "00_vocals_2m30_3m00.wav")

y48, sr48 = sf.read(inp_48k, always_2d=True, dtype="float32")
mono48 = np.mean(y48, axis=1)
sr16 = 16000
y16 = librosa.resample(mono48, orig_sr=sr48, target_sr=sr16).astype(np.float32)

peak16 = float(np.max(np.abs(y16))) + 1e-12
scale = 0.85 / peak16
y16_norm = y16 * scale

print("Loading MossFormer2_SS_16K...", flush=True)
cv = ClearVoice(task="speech_separation", model_names=["MossFormer2_SS_16K"])

def run_chunk(chunk_audio: np.ndarray, idx: int):
    tmp = os.path.join(EXP_DIR, f"_tmp_chunk_{idx}.wav")
    sf.write(tmp, chunk_audio, sr16, subtype="PCM_16")
    t0 = time.time()
    out_raw = cv(input_path=tmp, online_write=False)
    dt = time.time() - t0
    os.remove(tmp)

    arr = next(iter(out_raw.values())) if isinstance(out_raw, dict) else out_raw
    if isinstance(arr, (list, tuple)):
        s1, s2 = np.squeeze(np.asarray(arr[0], dtype=np.float32)), np.squeeze(np.asarray(arr[1], dtype=np.float32))
    else:
        arr = np.squeeze(np.asarray(arr, dtype=np.float32))
        if arr.shape[0] == 2:
            s1, s2 = arr[0], arr[1]
        else:
            s1, s2 = arr[:, 0], arr[:, 1]
    # Trim/pad to exact chunk length
    L = len(chunk_audio)
    s1 = s1[:L] if len(s1) >= L else np.pad(s1, (0, L - len(s1)))
    s2 = s2[:L] if len(s2) >= L else np.pad(s2, (0, L - len(s2)))
    print(f"  Chunk {idx} ({L/sr16:.1f}s) separated in {dt:.1f}s", flush=True)
    return s1, s2

# Process in 8-second chunks with 2-second overlap (hop = 6s) for fast O(T^2) inference & smooth stitching
chunk_len = 8 * sr16
hop_len = 6 * sr16
overlap = chunk_len - hop_len
total_len = len(y16_norm)

out1 = np.zeros(total_len, dtype=np.float32)
out2 = np.zeros(total_len, dtype=np.float32)
weight = np.zeros(total_len, dtype=np.float32)

pos = 0
c_idx = 0
while pos < total_len:
    end = min(pos + chunk_len, total_len)
    chunk = y16_norm[pos:end]
    if len(chunk) < 2 * sr16:
        # Extend backward if last tail is tiny
        pos = max(0, total_len - chunk_len)
        end = total_len
        chunk = y16_norm[pos:end]

    s1, s2 = run_chunk(chunk, c_idx)

    # Align speaker permutation with previous overlap using cosine similarity
    if c_idx > 0:
        ov_len = min(overlap, end - pos)
        prev1 = out1[pos:pos + ov_len] / (weight[pos:pos + ov_len] + 1e-8)
        prev2 = out2[pos:pos + ov_len] / (weight[pos:pos + ov_len] + 1e-8)
        cur1 = s1[:ov_len]
        cur2 = s2[:ov_len]
        same = float(np.dot(prev1, cur1) + np.dot(prev2, cur2))
        swap = float(np.dot(prev1, cur2) + np.dot(prev2, cur1))
        if swap > same:
            s1, s2 = s2, s1
            print(f"    (aligned speaker permutation on chunk {c_idx})", flush=True)

    # Linear crossfade window
    w = np.ones(len(chunk), dtype=np.float32)
    fade = min(overlap, len(chunk) // 2)
    if pos > 0:
        w[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
    if end < total_len:
        w[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)

    out1[pos:end] += s1 * w
    out2[pos:end] += s2 * w
    weight[pos:end] += w

    if end >= total_len:
        break
    pos += hop_len
    c_idx += 1

out1 = (out1 / (weight + 1e-8)) / scale
out2 = (out2 / (weight + 1e-8)) / scale

for idx, s in enumerate([out1, out2], 1):
    pk = float(np.max(np.abs(s))) + 1e-12
    if pk > 0.95:
        s = s * (0.95 / pk)
    out_path = os.path.join(EXP_DIR, f"expA_mossformer2_spk{idx}.wav")
    sf.write(out_path, s, sr16, subtype="PCM_24")
    rms_db = 20 * np.log10(float(np.sqrt(np.mean(s**2))) + 1e-12)
    S = np.abs(librosa.stft(s, n_fft=1024, hop_length=160))
    H, _ = librosa.decompose.hpss(S, margin=2.0)
    h_rat = float(np.mean(librosa.feature.rms(S=H)[0] / (librosa.feature.rms(S=S)[0] + 1e-12)))
    flat = float(np.median(librosa.feature.spectral_flatness(S=S)[0]))
    print(f"  -> expA_mossformer2_spk{idx}.wav | rms {rms_db:.1f} dB | mean H-ratio {h_rat:.2f} | med flat {flat:.5f}")
