# ---------- stage 1: навчання моделі ----------
FROM python:3.12-slim AS trainer

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-train.txt ./
RUN pip install --no-cache-dir -r requirements-train.txt

COPY src/ ./src/
COPY scripts/ ./scripts/

ARG EPOCHS=10
RUN python -m src.train --classes yes no up down --epochs ${EPOCHS} --seed 42 \
        --data-dir /build/data --out /build/artifacts \
    && python -m scripts.make_samples --data-dir /build/data \
        --model /build/artifacts/model.pt --out /build/samples

# ---------- stage 2: сервіс інференсу ----------
FROM python:3.12-slim AS runtime

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt

COPY src/ ./src/
COPY --from=trainer /build/artifacts ./artifacts
COPY --from=trainer /build/samples ./samples

ENV MODEL_PATH=/app/artifacts/model.pt \
    PORT=8000 \
    PYTHONUNBUFFERED=1

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
