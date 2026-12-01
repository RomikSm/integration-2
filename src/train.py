"""Навчання моделі та збереження артефактів у каталог artifacts/."""
import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src import data as data_mod
from src.model import ARCHITECTURE, KWSNet

MODEL_VERSION = "1.0.0"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


def accuracy(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return 100.0 * correct / max(total, 1)


def parse_args():
    p = argparse.ArgumentParser(description="Навчання аудіокласифікатора (keyword spotting)")
    p.add_argument("--classes", nargs="+", default=data_mod.DEFAULT_CLASSES)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    p.add_argument("--out", default="artifacts")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    train_ds = data_mod.SpeechCommandsDataset(args.data_dir, args.classes, "train")
    val_ds = data_mod.SpeechCommandsDataset(args.data_dir, args.classes, "val")
    test_ds = data_mod.SpeechCommandsDataset(args.data_dir, args.classes, "test")
    print(f"[train] classes={args.classes} train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size)
    test_dl = DataLoader(test_ds, batch_size=args.batch_size)

    model = KWSNet(len(args.classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    started = time.time()
    best_val, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_dl:
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y.numel()
        val_acc = accuracy(model, val_dl)
        if val_acc > best_val:
            best_val = val_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"[train] epoch {epoch}/{args.epochs} loss={total_loss / len(train_ds):.4f} val_acc={val_acc:.2f}%")

    model.load_state_dict(best_state)  # у продакшн іде найкраща за валідацією епоха
    test_acc = accuracy(model, test_dl)
    train_time = time.time() - started

    model_path = os.path.join(args.out, "model.pt")
    torch.save({"state_dict": model.state_dict(), "classes": args.classes,
                "architecture": ARCHITECTURE, "version": MODEL_VERSION}, model_path)
    size_kb = round(os.path.getsize(model_path) / 1024, 1)

    with open(os.path.join(args.out, "labels.json"), "w", encoding="utf-8") as f:
        json.dump(args.classes, f, ensure_ascii=False, indent=2)
    metrics = {
        "model_version": MODEL_VERSION,
        "architecture": ARCHITECTURE,
        "dataset": "Google Speech Commands (mini subset)",
        "classes": args.classes,
        "epochs": args.epochs,
        "seed": args.seed,
        "accuracy": round(test_acc, 2),
        "best_val_accuracy": round(best_val, 2),
        "model_size_kb": size_kb,
        "train_time_s": round(train_time, 1),
        "test_samples": len(test_ds),
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[train] best_val_accuracy={best_val:.2f}% test_accuracy={test_acc:.2f}% "
          f"model_size={size_kb} KB time={train_time:.1f}s")
    print(f"[train] artifacts saved to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
