# 手機錄下的現場駐唱，能修到什麼程度？

這是一支 4 分半的手機直錄現場影片：歌手在遠處透過舞台喇叭唱歌，而手機旁邊剛好坐著幾位聊得很起勁的觀眾。我們的人耳一聽就知道誰在唱歌、誰在聊天，但想用程式把聊天聲和環境底噪拿掉、又不把歌聲修壞，其實比想像中棘手得多。

> **核心原則**：以不傷及音樂本質（歌手的歌聲、自然殘響尾音與樂器動態）為第一優先，在此前提下，盡可能把雜音與觀眾干擾壓低。

這個 repo 記錄我一路試錯、拆解原理、抓出隱蔽 bug，最後把現場錄音修到「戴耳機聽也很舒服」的完整過程。它是個人實驗的心得筆記，不是一鍵通用的萬能工具，希望能給同樣想救回珍貴現場錄影的音樂愛好者或工程師一點參考。

## 幾個最有感的收穫

1. **跑模型前，先確認它的原生取樣率。** 我一開始為了和影片一致，把 48 kHz 直接餵給 44.1 kHz 訓練的模型；程式完全沒有報錯，結果只是「默默變差」（模型聽到的音高偏低約 1.5 個半音）。修正之後，原本得靠手工修補的幾處刺耳雜音竟然直接消失了。
2. **時間軸閘門切不掉「同時發生」的聊天。** 閘門在沒人唱的空檔很有用，但只要聊天和歌聲重疊就無能為力，還很容易把現場空間裡自然消散的歌聲尾音切得太倉促。
3. **別小看手機原始立體聲裡的空間線索。** 雖然 AI 分離後相位已不可靠，但回頭看原始音檔，在 250–2500 Hz 之間，舞台喇叭和身邊聊天的方向其實分得很開，做成溫和的軟遮罩就能把重疊碎念再往後推一層。
4. **不必追求切到百分之百無聲，少即是多。** 寧可留一點真實的現場呼吸感，也不要硬切出塑膠味；連最後多疊的一道傳統降噪，關掉之後聲音反而更通透。

完整的踩坑與實驗脈絡見 [實驗紀錄](docs/experiments.md)，最後定案的做法與參數見 [處理流程](docs/pipeline.md)。

![修正取樣率後的樂器軌頻譜](docs/images/spectrogram_44k.png)

## 為什麼沒有附上音檔

原始錄音裡包含歌手的現場演出、受版權保護的歌曲，以及旁人的私人對話，基於尊重與版權考量，這裡只公開程式碼、設定範例、頻譜圖與文字紀錄。文中所有聽感描述都是我自己戴耳機反覆比對的主觀感受，沒有做盲測，也沒有乾淨的參考音軌可以計算分離指標。

## 程式參考（當時是這樣跑的）

`src/` 裡的腳本是目前這套實驗整理出來的參考實作，大致可以直接執行，但它**不是**一套設計來開箱即用的通用工具，這份文件也不是使用手冊。無論是以後的我自己回來看，或是有興趣的讀者想拿去套在別的錄音上，都完全不必被這裡的流程、參數或套件綁住——拿其中的想法、某一段模組，甚至只當成避坑筆記都很好。

以下僅留存當時的執行環境與指令紀錄供參考（Python 3.12 + PATH 上的 [FFmpeg](https://ffmpeg.org/)）：

```bash
python -m venv .venv
.venv/Scripts/activate          # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt

python src/extract_audio.py your_video.mov
python src/separate.py          # 首次執行會下載三個模型，每個約 870 MB
cp configs/example.yaml configs/mysong.yaml   # 時間點只對應我原本那首歌，參考格式用
python src/master.py --config configs/mysong.yaml --tag v1 --no-denoise --mud-cut-db=-1
python src/mux_video.py your_video.mov output/v1.wav   # 選用：無損影像直拷，合成回影片
```

跑完會產生 `output/v1.wav`、`output/v1.flac`，以及選用的 `output/v1.mp4`（加 `--lossless-mov` 會多留一份內嵌 24-bit PCM 的 `.mov`）。

如果要實際跑看看，幾個當時的經驗背景先寫在前面：

- **純 CPU 很花時間。** 在沒有獨立顯示卡的文書筆電上，4 分半的歌光是三階段分離就要約 1.5 小時；若改在 Apple Silicon（MacBook Pro）或具 CUDA 獨顯的機器上，通常只需要幾分鐘。
- **`configs/example.yaml` 只是那一首歌的紀錄。** 裡面的秒數完全綁定在我原本那支 4 分 27 秒的錄影上，換任何其他檔案都需要重新聽過並調整（或乾脆自己改寫邏輯）。
- **空間遮罩有它的物理前提**，假設手機大致固定且為立體聲收音；若錄音條件不符，直接 `--skip-spatial` 略過即可。
- **「無損」指的是輸出封裝格式。** 來源原本就是手機影片的 AAC 音軌，壓縮時失去的資訊不會憑空回來，只是確保後續處理與輸出不再造成二次壓縮損耗。
- 已經跑完的分離階段會自動跳過；若要另開一組測試，可用 `--work-dir` 換資料夾。

## 目錄結構

```
src/          最後定案的處理管線（抽音、分離、空間遮罩、母帶、影片重封裝）
configs/      每首歌專屬的時間點設定範例
docs/         處理流程、實驗紀錄、關鍵頻譜圖
experiments/  當時一路試錯的實驗腳本（保留原貌供對照）
```

## 授權

本專案程式碼採 [MIT](LICENSE) 授權。相依套件與模型權重各自適用原本的授權條款，其中 [pedalboard](https://github.com/spotify/pedalboard) 為 GPLv3；如果你打算散布包含它的成品，請務必自行確認授權義務。本 repo 不包含任何模型權重檔。

## 致謝

感謝 [audio-separator](https://github.com/nomadkaraoke/python-audio-separator)、Mel-Band RoFormer 社群模型的作者（aufr33、viperx 等）、[ClearerVoice-Studio](https://github.com/modelscope/ClearerVoice-Studio)，以及 librosa、noisereduce、pyloudnorm、pedalboard 等開源工具。

這個專案是在 AI 夥伴 Helium、Neon、Opus 的協助下完成的。
