"""REST API сервісу розпізнавання голосових команд (FastAPI)."""
import os

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.inference import Classifier

MODEL_PATH = os.environ.get("MODEL_PATH", "artifacts/model.pt")

app = FastAPI(title="KWS API", version="1.0.0",
              description="Розпізнавання голосових команд (Google Speech Commands)")
classifier = Classifier(MODEL_PATH)


@app.get("/health")
def health():
    """Перевірка живучості сервісу, використовується в HEALTHCHECK."""
    return {"status": "ok"}


@app.get("/model-info")
def model_info():
    """Архітектура, класи, розмір моделі та accuracy з metrics.json."""
    metrics = classifier.metrics()
    return {
        "model_version": classifier.version,
        "architecture": classifier.architecture,
        "classes": classifier.classes,
        "model_size_kb": classifier.size_kb,
        "accuracy": metrics.get("accuracy"),
        "dataset": metrics.get("dataset"),
        "epochs": metrics.get("epochs"),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Приймає .wav і повертає клас, ймовірності та latency інференсу."""
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Порожній файл")
    try:
        label, probabilities, latency_ms = classifier.predict(content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Не вдалося обробити аудіофайл: {exc}")
    return {
        "label": label,
        "confidence": probabilities[label],
        "probabilities": probabilities,
        "latency_ms": latency_ms,
        "model_version": classifier.version,
    }
