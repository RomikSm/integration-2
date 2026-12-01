"""Оцінка точності збереженої моделі на тестовому наборі."""
import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from src.data import SpeechCommandsDataset
from src.model import KWSNet


def parse_args():
    p = argparse.ArgumentParser(description="Accuracy моделі на тестовому наборі")
    p.add_argument("--model", default=os.environ.get("MODEL_PATH", "artifacts/model.pt"))
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    p.add_argument("--batch-size", type=int, default=32)
    return p.parse_args()


def main():
    args = parse_args()
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=False)
    classes = checkpoint["classes"]
    model = KWSNet(len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    dataset = SpeechCommandsDataset(args.data_dir, classes, "test")
    loader = DataLoader(dataset, batch_size=args.batch_size)

    correct = total = 0
    per_class = {c: [0, 0] for c in classes}
    with torch.no_grad():
        for x, y in loader:
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.numel()
            for p, t in zip(pred.tolist(), y.tolist()):
                per_class[classes[t]][1] += 1
                per_class[classes[t]][0] += int(p == t)

    acc = 100.0 * correct / max(total, 1)
    print(f"[evaluate] model={args.model} classes={classes}")
    for c, (ok, n) in per_class.items():
        print(f"[evaluate] {c:>5}: {100.0 * ok / max(n, 1):.2f}% ({ok}/{n})")
    print(f"[evaluate] accuracy={acc:.2f}% on {total} test samples")
    print(json.dumps({"accuracy": round(acc, 2), "test_samples": total}))


if __name__ == "__main__":
    main()
