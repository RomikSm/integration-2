"""Перевірка сервісу на еталонних зразках: кожен файл має розпізнатися правильно."""
import argparse
import json
import os
import sys

import requests


def parse_args():
    p = argparse.ArgumentParser(description="Golden-sample перевірка моделі")
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--expected", default="samples/expected.json")
    p.add_argument("--out", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    with open(args.expected, encoding="utf-8") as f:
        expected = json.load(f)
    samples_dir = os.path.dirname(args.expected) or "."
    url = args.url.rstrip("/") + "/predict"

    results, passed = [], 0
    for name, label in expected.items():
        with open(os.path.join(samples_dir, name), "rb") as f:
            response = requests.post(url, files={"file": (name, f.read(), "audio/wav")})
        response.raise_for_status()
        body = response.json()
        ok = body["label"] == label
        passed += int(ok)
        results.append({"file": name, "expected": label, "predicted": body["label"],
                        "confidence": body["confidence"], "latency_ms": body["latency_ms"], "ok": ok})
        print(f"[verify] {name}: expected={label} predicted={body['label']} "
              f"confidence={body['confidence']} {'OK' if ok else 'FAILED'}")

    summary = {"passed": passed, "total": len(expected), "results": results}
    print(f"[verify] passed {passed}/{len(expected)} golden samples")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
    sys.exit(0 if passed == len(expected) else 1)


if __name__ == "__main__":
    main()
