"""
Stages 1-3: three cascaded Mel-Band RoFormer passes (crowd -> denoise -> vocals/instrumental).

IMPORTANT: these models are trained at 44.1 kHz. audio-separator 0.49.1 loads audio at whatever
`sample_rate` you pass and feeds it straight to the model without checking the model's YAML, so a
48 kHz setting fails silently. We resample to 44.1 kHz, separate, then resample back to 48 kHz.
"""

import argparse
import logging
import os
import shutil
import time

import numpy as np
import soundfile as sf

from dsp import db, find_ffmpeg, peak_db, resample_stereo

MODEL_SR = 44100
WORK_SR = 48000

CROWD_MODEL = "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt"
DENOISE_MODEL = "denoise_mel_band_roformer_aufr33_sdr_27.9959.ckpt"
VOCALS_MODEL = "vocals_mel_band_roformer.ckpt"


def describe(path: str) -> str:
    data, sr = sf.read(path, always_2d=True)
    return f"{len(data)/sr:.2f}s | {sr}Hz | peak {peak_db(data):.2f} dBFS | rms {db(data):.2f} dBFS"


def run_stage(stage: str, model: str, input_wav: str, stem_map: dict, out_dir: str, model_dir: str) -> dict:
    """
    Run one model and rename its outputs.
    stem_map: {tuple of names audio-separator may put in "(...)": target filename}
    """
    targets = {k: os.path.join(out_dir, v) for k, v in stem_map.items()}
    if all(os.path.exists(p) for p in targets.values()):
        print(f"[{stage}] Already complete, skipping.")
        return targets

    from audio_separator.separator import Separator

    print(f"\n=== [{stage}] {model} ===", flush=True)
    t0 = time.time()
    tmp_dir = os.path.join(out_dir, f"_tmp_{stage}")
    os.makedirs(tmp_dir, exist_ok=True)

    sep = Separator(
        log_level=logging.INFO,
        model_file_dir=model_dir,
        output_dir=tmp_dir,
        output_format="WAV",
        sample_rate=MODEL_SR,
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
    sep.load_model(model_filename=model)
    out_files = sep.separate(input_wav)
    print(f"[{stage}] Finished in {time.time() - t0:.1f}s", flush=True)

    matched, remaining = {}, []
    for f in out_files:
        src = f if os.path.isabs(f) else os.path.join(tmp_dir, f)
        low = os.path.basename(src).lower()
        for key, dst in targets.items():
            if key not in matched and any(f"({c})" in low for c in key):
                shutil.move(src, dst)
                matched[key] = dst
                break
        else:
            remaining.append(src)

    # If exactly one stem and one file are left over, they belong together.
    unmatched = [k for k in targets if k not in matched]
    if len(unmatched) == 1 and len(remaining) == 1:
        shutil.move(remaining[0], targets[unmatched[0]])
        matched[unmatched[0]] = targets[unmatched[0]]

    shutil.rmtree(tmp_dir, ignore_errors=True)
    if len(matched) != len(targets):
        raise RuntimeError(f"[{stage}] Could not match stems from {out_files}")
    for p in matched.values():
        print(f"  -> {os.path.basename(p)}: {describe(p)}", flush=True)
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="output", help="Working directory (default: output)")
    parser.add_argument("--model-dir", default=".models", help="Where model weights are downloaded/cached")
    args = parser.parse_args()

    find_ffmpeg()  # audio-separator needs ffmpeg on PATH
    model_dir = os.path.abspath(args.model_dir)
    raw_path = os.path.join(args.work_dir, "stems", "00_raw.wav")
    out_dir = os.path.abspath(os.path.join(args.work_dir, "stems_44k"))
    os.makedirs(out_dir, exist_ok=True)

    raw, sr = sf.read(raw_path, always_2d=True, dtype="float32")
    assert sr == WORK_SR, f"Expected {WORK_SR} Hz input, got {sr}"

    raw_44k_path = os.path.join(out_dir, "00_raw_44k.wav")
    if not os.path.exists(raw_44k_path):
        sf.write(raw_44k_path, resample_stereo(raw, WORK_SR, MODEL_SR), MODEL_SR, subtype="PCM_24")

    crowd_keys, clean_keys = ("crowd",), ("other", "no crowd", "nocrowd")
    s1 = run_stage(
        "01_crowd", CROWD_MODEL, raw_44k_path,
        {crowd_keys: "01_removed_crowd_44k.wav", clean_keys: "01_stage_nocrowd_44k.wav"},
        out_dir, model_dir,
    )

    dry_keys, noise_keys = ("dry", "no noise", "nonoise"), ("other", "noise")
    s2 = run_stage(
        "02_denoise", DENOISE_MODEL, s1[clean_keys],
        {dry_keys: "02_stage_denoised_44k.wav", noise_keys: "02_removed_noise_44k.wav"},
        out_dir, model_dir,
    )

    run_stage(
        "03_vocals", VOCALS_MODEL, s2[dry_keys],
        {("vocals",): "03_vocals_44k.wav", ("instrumental", "other"): "03_instrumental_44k.wav"},
        out_dir, model_dir,
    )

    # Back to 48 kHz, sample-aligned with 00_raw.wav (needed by the spatial mask).
    for name in ("01_removed_crowd", "02_removed_noise", "03_vocals", "03_instrumental"):
        d44, _ = sf.read(os.path.join(out_dir, f"{name}_44k.wav"), always_2d=True, dtype="float32")
        d48 = resample_stereo(d44, MODEL_SR, WORK_SR, target_len=len(raw))
        sf.write(os.path.join(out_dir, f"{name}.wav"), np.clip(d48, -0.99, 0.99), WORK_SR, subtype="PCM_24")
        print(f"  -> {name}.wav (48 kHz)", flush=True)


if __name__ == "__main__":
    main()
