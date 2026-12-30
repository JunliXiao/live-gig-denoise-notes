import os
import time
import shutil
import logging
import numpy as np
import soundfile as sf

venv_scripts = os.path.abspath(os.path.join(".venv", "Scripts"))
os.environ["PATH"] = venv_scripts + os.pathsep + os.environ.get("PATH", "")

from audio_separator.separator import Separator

MODEL_DIR = os.path.abspath(".models")
EXP_DIR = os.path.abspath(os.path.join("output", "exp_2m30_3m00"))
inp = os.path.join(EXP_DIR, "00_vocals_2m30_3m00.wav")


def run_model(label: str, model_file: str, primary_kw: str, out_primary: str, out_secondary: str):
    tmp_dir = os.path.join(EXP_DIR, f"_tmp_{label}")
    os.makedirs(tmp_dir, exist_ok=True)
    print(f"\n=== [{label}] {model_file} ===", flush=True)
    t0 = time.time()
    sep = Separator(
        log_level=logging.INFO,
        model_file_dir=MODEL_DIR,
        output_dir=tmp_dir,
        output_format="WAV",
        sample_rate=48000,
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
    outs = sep.separate(inp)
    print(f"[{label}] Finished in {time.time()-t0:.1f}s: {outs}", flush=True)
    for f in outs:
        src = f if os.path.isabs(f) else os.path.join(tmp_dir, f)
        low = os.path.basename(src).lower()
        dst = os.path.join(EXP_DIR, out_primary if f"({primary_kw})" in low else out_secondary)
        shutil.move(src, dst)
        d, sr = sf.read(dst, always_2d=True)
        rms = 20 * np.log10(float(np.sqrt(np.mean(d**2))) + 1e-12)
        pk = 20 * np.log10(float(np.max(np.abs(d))) + 1e-12)
        print(f"  -> {os.path.basename(dst)} | rms {rms:.1f} dB | peak {pk:.1f} dB", flush=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)


# Exp B: 48 kHz Karaoke (Lead Vocal vs Secondary/Backing Voices)
run_model(
    label="expB_karaoke",
    model_file="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
    primary_kw="vocals",
    out_primary="expB_karaoke_lead.wav",
    out_secondary="expB_karaoke_other.wav",
)

# Exp C: 48 kHz Cascade Crowd Removal directly on isolated vocals
run_model(
    label="expC_crowd_on_vocals",
    model_file="mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt",
    primary_kw="crowd",
    out_primary="expC_crowd_removed.wav",
    out_secondary="expC_vocals_clean.wav",
)
