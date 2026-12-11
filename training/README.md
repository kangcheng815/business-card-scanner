# 名片切割模型（訓練用，平常不需要）

系統平常用 `app/models/card_seg.onnx` 這個小模型（約 4 MB）幫忙切名片：
名片在掃描器上**一張貼一張、中間沒有空隙**時，傳統的「找邊界」方法分不開，
模型會逐像素判斷「這裡是不是名片」「這裡是不是名片的中間」，
互相貼著的名片中間部分不會連在一起，所以數得出幾張、也框得出每一張。

模型檔不存在或壞掉時，系統自動退回原本的切割方式，不會停擺。

## 什麼時候需要重新訓練

* 某一類掃描（特別的底色、特別的排法）一直切錯，又不想每次手動 ✂ 重新切割。
* 一般使用不需要碰這個資料夾。

## 怎麼訓練（全部在這台電腦上，不上傳任何資料）

需要另外約 1 GB 的訓練環境（PyTorch CPU 版），和程式本身的環境分開：

```powershell
py -3.11 -m venv training\.venv
training\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
training\.venv\Scripts\python.exe -m pip install onnx onnxscript numpy opencv-python-headless pillow pymupdf
```

1. 從 `data\uploads` 裡已上傳的照片切出真實名片當素材（可略過）：

   ```powershell
   .venv\Scripts\python.exe training\export_real_cards.py
   ```

   `--hold-out` 指定的頁面（預設是那份緊貼的掃描）不拿來訓練，留著檢查模型。

2. 產生 1500 張隨機假名片：

   ```powershell
   .venv\Scripts\python.exe training\synth.py render-bank 1500
   ```

3. 訓練（16 核 CPU 約 2–3 小時）：

   ```powershell
   training\.venv\Scripts\python.exe training\train.py --steps 6000
   ```

   訓練時把名片隨機排成「緊貼的掃描」「有空隙的掃描」「桌上的手機照片」「單張特寫」，
   加上掃描器的細陰影線、底色、模糊、雜訊等。結束後寫入 `app/models/card_seg.onnx`。

4. 檢查（真實照片、緊貼掃描、測試頁；會輸出疊框圖）：

   ```powershell
   .venv\Scripts\python.exe training\evaluate.py
   .venv\Scripts\python.exe -m pytest -q
   ```

`training\work\`（素材、檢查點、紀錄）和 `training\.venv\` 都可以刪掉，不影響程式運作。
注意：素材含有你們真實名片的影像，請只留在這台電腦上。
