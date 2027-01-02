FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    GRADIO_SERVER_NAME=0.0.0.0 \
    RENDER=true

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py .
COPY src ./src
COPY data/processed/parquet ./data/processed/parquet
COPY data/external ./data/external
COPY models ./models

RUN useradd --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p logs \
    && chown -R appuser:appuser /app/logs
USER appuser
EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.getenv('PORT', '10000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/healthz', timeout=4).read()" || exit 1

CMD ["python", "-u", "app.py"]
