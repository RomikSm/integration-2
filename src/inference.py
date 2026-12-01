"""Завантаження навченої моделі та інференс одного аудіофрагмента."""
import io
import json
import os
import time

import torch

from src.data import MelSpectrogram, load_wav
from src.model import KWSNet


class Classifier:
    """Модель завантажується один раз і далі лише виконує інференс."""

    def __init__(self, model_path):
        self.model_path = model_path
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        self.classes = checkpoint["classes"]
        self.architecture = checkpoint.get("architecture", "CNN")
        self.version = checkpoint.get("version", "1.0.0")
        self.model = KWSNet(len(self.classes))
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()
        self.to_mel = MelSpectrogram()

    @property
    def size_kb(self):
        return round(os.path.getsize(self.model_path) / 1024, 1)

    def metrics(self):
        path = os.path.join(os.path.dirname(self.model_path), "metrics.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def predict(self, wav_bytes):
        """Повертає (label, probabilities, latency_ms); latency — препроцесинг + інференс."""
        started = time.perf_counter()
        waveform = load_wav(io.BytesIO(wav_bytes))
        features = self.to_mel(waveform).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(self.model(features), dim=1)[0]
        latency_ms = (time.perf_counter() - started) * 1000
        probabilities = {c: round(float(p), 4) for c, p in zip(self.classes, probs)}
        label = self.classes[int(probs.argmax())]
        return label, probabilities, round(latency_ms, 2)
