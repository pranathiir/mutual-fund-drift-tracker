FROM python:3.11-slim

# libgomp1: OpenMP runtime required by XGBoost on slim images
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

ENV PYTHONUNBUFFERED=1 \
    USE_POSTGRES=false \
    ENABLE_UPLOAD=false \
    PORT=8501
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8501/_stcore/health')" || exit 1

CMD ["./scripts/start.sh"]
