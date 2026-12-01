# KWS API — розпізнавання голосових команд

Невеликий сервіс класифікації односекундних аудіофрагментів (keyword spotting).
Модель — згорткова мережа поверх Mel-спектрограм, датасет — Google Speech Commands
(mini-підмножина), класи: `yes`, `no`, `up`, `down`.

## Структура

```
src/        data.py (датасет і Mel-спектрограми), model.py, train.py, evaluate.py,
            inference.py, api.py (FastAPI)
scripts/    make_samples.py, benchmark.py, verify_model.py, make_report.py
samples/    еталонні зразки (не беруть участі в навчанні) + expected.json
Dockerfile  образ із навченою моделлю та сервісом
```

## Запуск локально

```bash
python -m venv .venv
.venv/bin/pip install -r requirements-api.txt requests
.venv/bin/python -m src.train --classes yes no up down --epochs 10 --seed 42
.venv/bin/python -m uvicorn src.api:app --host 0.0.0.0 --port 8000
```

## Запуск у Docker

Основний `Dockerfile` — багатоступеневий: етап `trainer` навчає модель, етап `runtime`
містить лише сервіс і артефакти, працює від користувача `appuser` і має `HEALTHCHECK`.

```bash
docker build -t kws-api:2.0 .
docker run -d --name kws -p 8000:8000 kws-api:2.0
docker ps                       # статус healthy
curl http://localhost:8000/health
```

Для порівняння збережено односхідчастий варіант:

```bash
docker build -f Dockerfile.singlestage -t kws-api:1.0 .
docker images kws-api
```

Кількість епох для швидкої збірки в CI задається аргументом:
`docker build --build-arg EPOCHS=3 -t kws-api:ci .`

## API

| Метод | Шлях | Опис |
|---|---|---|
| GET | `/health` | перевірка живучості |
| GET | `/model-info` | версія, архітектура, класи, розмір моделі, accuracy |
| POST | `/predict` | приймає `.wav`, повертає клас, ймовірності та `latency_ms` |

Swagger UI — `http://localhost:8000/docs`.

```bash
curl -X POST http://localhost:8000/predict -F "file=@samples/yes.wav"
```

```json
{"label":"yes","confidence":1.0,"probabilities":{"yes":1.0,"no":0.0,"up":0.0,"down":0.0},
 "latency_ms":2.41,"model_version":"1.0.0"}
```

## Перевірка та вимірювання

```bash
python -m scripts.verify_model --url http://localhost:8000 --out metrics/verify.json
python -m scripts.benchmark --url http://localhost:8000 --n 100 --out metrics/latency.json
```
