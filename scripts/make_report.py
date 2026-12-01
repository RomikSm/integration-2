"""Формує Markdown-звіт пайплайна зі зібраних JSON-метрик."""
import argparse
import json
import os


def parse_args():
    p = argparse.ArgumentParser(description="Звіт пайплайна у Markdown")
    p.add_argument("--metrics", default="metrics")
    p.add_argument("--artifacts", default="artifacts")
    p.add_argument("--out", default="metrics/report.md")
    return p.parse_args()


def read_json(path):
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def main():
    args = parse_args()
    train = read_json(os.path.join(args.artifacts, "metrics.json"))
    verify = read_json(os.path.join(args.metrics, "verify.json"))
    latency = read_json(os.path.join(args.metrics, "latency.json"))
    server = latency.get("server_latency_ms", {})

    summary = {
        "commit": os.environ.get("GITHUB_SHA", "local")[:7],
        "event": os.environ.get("GITHUB_EVENT_NAME", "local"),
        "epochs": train.get("epochs"),
        "accuracy": train.get("accuracy"),
        "model_size_kb": train.get("model_size_kb"),
        "latency_ms": server,
        "golden_samples": {"passed": verify.get("passed"), "total": verify.get("total")},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(os.path.join(args.metrics, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    lines = [
        "## Результати пайплайна",
        "",
        "| Показник | Значення |",
        "|---|---|",
        f"| Commit | `{summary['commit']}` |",
        f"| Подія | `{summary['event']}` |",
        f"| Епох навчання | {summary['epochs']} |",
        f"| Accuracy, % | {summary['accuracy']} |",
        f"| Розмір моделі, КБ | {summary['model_size_kb']} |",
        f"| Latency mean / p50 / p95, мс | {server.get('mean')} / {server.get('p50')} / {server.get('p95')} |",
        f"| Еталонні зразки | {summary['golden_samples']['passed']}/{summary['golden_samples']['total']} |",
        "",
    ]
    if verify.get("results"):
        lines += ["### Еталонні зразки", "", "| Файл | Очікувано | Передбачено | Впевненість |", "|---|---|---|---|"]
        lines += [f"| {r['file']} | {r['expected']} | {r['predicted']} | {r['confidence']} |"
                  for r in verify["results"]]
        lines.append("")

    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
