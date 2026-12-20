FROM python:3.12-slim

# OCR (Türkçe + İngilizce) ve Türkçe karakter destekli yazı tipleri
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-tur tesseract-ocr-eng fonts-liberation curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Tesseract'ın daha isabetli "best" Türkçe/İngilizce modelleri (indirilemezse standart modeller kullanılır)
RUN mkdir -p /opt/tessdata && \
    ( curl -fsSL -o /opt/tessdata/tur.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/main/tur.traineddata && \
      curl -fsSL -o /opt/tessdata/eng.traineddata https://github.com/tesseract-ocr/tessdata_best/raw/main/eng.traineddata ) \
    || (rm -f /opt/tessdata/*.traineddata; echo "tessdata_best indirilemedi; standart modeller kullanılacak")

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 DATA_DIR=/data PORT=5000 TESSDATA_BEST=/opt/tessdata
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py .

RUN useradd -m appuser && mkdir -p /data && chown appuser /data
USER appuser
VOLUME /data
EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:5000/healthz')"
# Yapay zeka çağrıları uzun sürebildiği için timeout yüksek
CMD ["gunicorn", "-b", "0.0.0.0:5000", "-w", "2", "--threads", "4", "--timeout", "180", "app:app"]
