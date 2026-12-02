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

`Dockerfile` має дві цілі: `trainer` навчає модель під час `docker run`, а `runtime`
містить лише сервіс і готові артефакти, працює від користувача `appuser` і має `HEALTHCHECK`.

```bash
docker build --target trainer -t kws-trainer:1.0 .
docker run --rm -v "$PWD/artifacts:/artifacts" kws-trainer:1.0 \
    --classes yes no up down --epochs 10 --seed 42 --out /artifacts

docker build --target runtime -t kws-api:3.0 .
docker run -d --name kws -p 8000:8000 kws-api:3.0
docker ps                       # статус healthy
curl http://localhost:8000/health
```

Для порівняння збережено односхідчастий варіант (навчання під час збірки):

```bash
docker build -f Dockerfile.singlestage -t kws-api:1.0 .
docker images kws-api
```

## CI/CD

`.github/workflows/ml-pipeline.yml` — пайплайн `lint → train → verify → build-push`:
навчання виконується в контейнері, модель і звіт зберігаються як артефакти,
а після злиття в `main` образ публікується у GHCR.

Пороги якості залежать від події: для `pull_request` модель навчається 3 епохи
і поріг accuracy становить 60 % (перевіряється працездатність пайплайна),
для `push` у `main` — 10 епох і поріг 80 % (перевіряється якість моделі).

```bash
docker pull ghcr.io/romiksm/integration-2/kws-api:latest
```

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
