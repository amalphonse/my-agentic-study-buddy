# Smart Study Buddy v2: API + chat page.
# Build:  docker build -t study-buddy .
# Run:    docker run --rm -p 8000:8000 --env-file .env -e APP_ENV=production study-buddy
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HOME=/opt/hf-cache

WORKDIR /app

# CPU-only PyTorch first: the default wheel pulls multi-GB CUDA libraries the server can't use.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY requirements.txt .
RUN pip install -r requirements.txt

# Download both models at BUILD time so a cold start never waits on Hugging Face.
RUN python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY buddy ./buddy
COPY api ./api
COPY demo_notes ./demo_notes

# Run as an unprivileged user. /data is where a persistent disk can be mounted for the usage counters.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /data \
    && chown -R app:app /app /data /opt/hf-cache
USER app

ENV APP_ENV=production \
    NOTES_DIR=/app/demo_notes \
    USAGE_DB_PATH=/data/usage.db \
    LOG_JSON=on \
    LOG_LEVEL=INFO \
    TRUST_PROXY=on \
    PORT=8000

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD python -c "import os,urllib.request as u; u.urlopen('http://127.0.0.1:%s/health' % os.environ.get('PORT','8000'), timeout=4)"

# --proxy-headers: Render terminates TLS, so trust X-Forwarded-* for the client IP and https scheme.
CMD ["sh", "-c", "exec uvicorn api.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
