# 實驗腳本

這些是當時實際用過的腳本，**保留原貌**（只改了輸出檔名），用來對照[實驗紀錄](../docs/experiments.md)。它們沒有整理成可重複使用的工具，不保證能直接執行。

| 檔案 | 內容 |
| :-- | :-- |
| `01_dsp_and_noisegate.py` | 第一版母帶，含即時閘門 |
| `02_offline_svad.py` | 離線歌聲偵測閘門 |
| `03_speech_separation_mossformer2.py` | 語音分離模型 |
| `04_karaoke_and_second_crowd.py` | Karaoke 模型、二次去觀眾 |
| `05_v1_master_and_repair.py` | 取樣率修正前的定案版，含局部頻譜修補 |
| `06_spatial_mvdr.py` | 空間分析與波束成形 |
| `07_samplerate_fix_check.py` | 在 30 秒片段上驗證取樣率修正 |

執行上的前提：

- 要在 repo 根目錄執行，路徑寫死為 `output/...`。
- 多數讀的是舊流程（48 kHz 直接分離）的 `output/stems/03_*.wav` 等檔案，目前的 `src/separate.py` 不會產生。
- 30 秒實驗需要 `output/exp_2m30_3m00/00_vocals_2m30_3m00.wav`（人聲軌的 2:30–3:00），當時的切割步驟沒有留下腳本。
- 部分腳本預期 FFmpeg 在 `.venv/Scripts/ffmpeg.exe`（Windows）。
- `03` 另需 `pip install clearvoice==0.1.2`，裝完請再執行 `pip install rotary-embedding-torch==0.6.5`。
