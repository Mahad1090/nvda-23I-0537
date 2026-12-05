FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN apt-get update && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

# Volume mount points owned by the runtime user so empty named volumes inherit it.
# /app/data -> /data: the mounted development CSV is also found at the repo-relative path (make test/train).
RUN useradd --uid 10001 --create-home app \
    && mkdir -p /evidence /models /mlruns /data \
    && chown app:app /evidence /models /mlruns \
    && ln -s /data /app/data

COPY . .
# container-path defaults (same as .env.example) so the image also runs standalone; compose/.env override them
ENV DATASET_PATH=/data/nvda.csv EVIDENCE_PATH=/evidence MODEL_DIR=/models MLFLOW_TRACKING_URI=file:///mlruns
ARG GIT_SHA=unknown
ENV GIT_SHA=$GIT_SHA
USER app

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
# one worker: the agent thread and the Prometheus registry live in this process
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
