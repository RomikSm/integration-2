"""Вимірювання latency сервісу: N запитів до /predict після розігріву."""
import argparse
import json
import os
import statistics
import time

import requests


def parse_args():
    p = argparse.ArgumentParser(description="Бенчмарк latency інференсу")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--file", default="samples/yes.wav")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--out", default=None)
    return p.parse_args()


def percentile(values, q):
    values = sorted(values)
    k = max(0, min(len(values) - 1, round(q / 100 * len(values)) - 1))
    return values[k]


def main():
    args = parse_args()
    with open(args.file, "rb") as f:
        payload = f.read()
    url = args.url.rstrip("/") + "/predict"

    def send():
        started = time.perf_counter()
        response = requests.post(url, files={"file": (os.path.basename(args.file), payload, "audio/wav")})
        client_ms = (time.perf_counter() - started) * 1000
        response.raise_for_status()
        return response.json()["latency_ms"], client_ms

    for _ in range(args.warmup):
        send()
    server, client = [], []
    for _ in range(args.n):
        s, c = send()
        server.append(s)
        client.append(c)

    result = {
        "requests": args.n,
        "server_latency_ms": {"mean": round(statistics.mean(server), 2),
                              "p50": round(percentile(server, 50), 2),
                              "p95": round(percentile(server, 95), 2)},
        "client_latency_ms": {"mean": round(statistics.mean(client), 2),
                              "p50": round(percentile(client, 50), 2),
                              "p95": round(percentile(client, 95), 2)},
    }
    print(json.dumps(result, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"[benchmark] saved to {args.out}")


if __name__ == "__main__":
    main()
