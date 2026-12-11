# 名片整理系統：NAS / Linux 用的容器（Synology Container Manager、QNAP Container Station…）。
# 文字辨識用 RapidOCR（CPU、離線，模型檔在套件裡）。資料放在掛進來的 /app/data。
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    TZ=Asia/Taipei \
    CARDS_OCR_ENGINE=rapidocr

# tzdata: 時間戳記用台灣時間（和 Windows 版一致）
RUN apt-get update \
 && apt-get install -y --no-install-recommends tzdata \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt constraints.txt ./
RUN pip install -r requirements.txt -c constraints.txt

COPY app ./app
# 建置時就載入一次辨識模型：套件或模型有問題會在這裡失敗，而不是等到第一張名片
RUN python -c "from app import ocr_rapid; ocr_rapid.check(); print('RapidOCR ok')"

VOLUME /app/data
EXPOSE 8000
HEALTHCHECK --interval=60s --timeout=10s --start-period=60s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/api/stats' % os.environ.get('CARDS_PORT', '8000'), timeout=8)"
CMD ["python", "-m", "app"]
