# Односхідчастий образ (ЛР №1): навчання і сервіс в одному образі
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-train.txt requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-train.txt -r requirements-api.txt

COPY src/ ./src/
COPY scripts/ ./scripts/

ARG EPOCHS=10
RUN python -m src.train --classes yes no up down --epochs ${EPOCHS} --seed 42 \
        --data-dir /app/data --out /app/artifacts \
    && python -m scripts.make_samples --data-dir /app/data --model /app/artifacts/model.pt --out /app/samples

ENV MODEL_PATH=/app/artifacts/model.pt \
    PORT=8000 \
    PYTHONUNBUFFERED=1

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
