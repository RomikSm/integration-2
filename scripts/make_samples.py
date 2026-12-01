"""Копіює еталонні зразки з датасету в samples/ і створює expected.json.

Еталонним стає перший з кандидатів (вони не брали участі в навчанні), який модель
розпізнає правильно з впевненістю не нижче порогу — такі зразки фіксують очікувану
поведінку сервісу і дають змогу ловити регресії препроцесингу чи навчання.
"""
import argparse
import json
import os
import shutil

from src import data as data_mod
from src.inference import Classifier


def parse_args():
    p = argparse.ArgumentParser(description="Підготовка еталонних зразків")
    p.add_argument("--classes", nargs="+", default=data_mod.DEFAULT_CLASSES)
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR", "data"))
    p.add_argument("--model", default=os.environ.get("MODEL_PATH", "artifacts/model.pt"))
    p.add_argument("--min-confidence", type=float, default=0.9)
    p.add_argument("--out", default="samples")
    return p.parse_args()


def pick(classifier, label, paths, min_confidence):
    best_path, best_confidence = paths[0], -1.0
    for path in paths:
        with open(path, "rb") as f:
            predicted, probabilities, _ = classifier.predict(f.read())
        confidence = probabilities[label]
        if predicted == label and confidence >= min_confidence:
            return path, confidence
        if confidence > best_confidence:
            best_path, best_confidence = path, confidence
    return best_path, best_confidence


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    classifier = Classifier(args.model)
    expected = {}
    for label, paths in data_mod.golden_files(args.data_dir, args.classes).items():
        path, confidence = pick(classifier, label, paths, args.min_confidence)
        target = f"{label}.wav"
        shutil.copyfile(path, os.path.join(args.out, target))
        expected[target] = label
        print(f"[samples] {os.path.basename(path)} -> {target} (confidence={confidence:.4f})")
    with open(os.path.join(args.out, "expected.json"), "w", encoding="utf-8") as f:
        json.dump(expected, f, ensure_ascii=False, indent=2)
    print(f"[samples] expected.json: {expected}")


if __name__ == "__main__":
    main()
