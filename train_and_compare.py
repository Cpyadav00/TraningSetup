#!/usr/bin/env python3
"""Train fastText and TF-IDF models, tune safety thresholds, and compare them.

Run clean_dataset.py before this script. The test set is touched only after each
model family has selected its best configuration on the validation set.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import fasttext
    import joblib
    import numpy as np
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    from sklearn.pipeline import FeatureUnion, Pipeline
except ImportError as error:
    missing = getattr(error, "name", str(error))
    raise SystemExit(
        f"Missing training package: {missing}\n"
        "Activate the training environment and run:\n"
        "  python -m pip install -r requirements-training.txt"
    ) from error


LABELS = ("Ignore", "Expense", "Income")
LABEL_FROM_FASTTEXT = {f"__label__{label.lower()}": label for label in LABELS}


@dataclass
class Candidate:
    family: str
    name: str
    config: dict[str, Any]
    threshold: float
    validation_metrics: dict[str, float]
    model: Any


def read_csv_rows(path: Path) -> tuple[list[str], list[str]]:
    messages: list[str] = []
    labels: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None or not {"message", "label"}.issubset(reader.fieldnames):
            raise ValueError(f"{path} must contain message and label columns")
        for row in reader:
            messages.append(row["message"])
            labels.append(row["label"])
    return messages, labels


def classification_metrics(y_true: list[str], y_pred: list[str]) -> dict[str, float]:
    report = classification_report(
        y_true, y_pred, labels=list(LABELS), output_dict=True, zero_division=0
    )
    true_transactions = sum(label != "Ignore" for label in y_true)
    predicted_transactions = sum(label != "Ignore" for label in y_pred)
    correct_transactions = sum(
        truth == prediction and truth != "Ignore"
        for truth, prediction in zip(y_true, y_pred)
    )
    transaction_precision = (
        correct_transactions / predicted_transactions if predicted_transactions else 1.0
    )
    transaction_recall = (
        correct_transactions / true_transactions if true_transactions else 0.0
    )
    macro_f1 = float(f1_score(y_true, y_pred, labels=list(LABELS), average="macro"))
    return {
        "accuracy": float(report["accuracy"]),
        "macro_f1": macro_f1,
        "ignore_f1": float(report["Ignore"]["f1-score"]),
        "expense_precision": float(report["Expense"]["precision"]),
        "expense_recall": float(report["Expense"]["recall"]),
        "expense_f1": float(report["Expense"]["f1-score"]),
        "income_precision": float(report["Income"]["precision"]),
        "income_recall": float(report["Income"]["recall"]),
        "income_f1": float(report["Income"]["f1-score"]),
        "transaction_precision": float(transaction_precision),
        "transaction_recall": float(transaction_recall),
        # Wrong automatic imports are costly, so precision contributes to selection.
        "safety_score": float(0.70 * macro_f1 + 0.30 * transaction_precision),
    }


def apply_threshold(
    probabilities: np.ndarray, threshold: float
) -> list[str]:
    top_indices = probabilities.argmax(axis=1)
    predictions: list[str] = []
    for row_index, class_index in enumerate(top_indices):
        label = LABELS[int(class_index)]
        confidence = float(probabilities[row_index, class_index])
        if label != "Ignore" and confidence < threshold:
            label = "Ignore"
        predictions.append(label)
    return predictions


def tune_threshold(
    probabilities: np.ndarray, y_true: list[str]
) -> tuple[float, dict[str, float]]:
    best: tuple[float, float, dict[str, float]] | None = None
    for threshold in np.arange(0.30, 0.951, 0.025):
        metrics = classification_metrics(y_true, apply_threshold(probabilities, float(threshold)))
        key = (metrics["safety_score"], metrics["macro_f1"])
        if best is None or key > (best[2]["safety_score"], best[2]["macro_f1"]):
            best = (float(threshold), metrics["macro_f1"], metrics)
    assert best is not None
    return best[0], best[2]


def probabilities_in_label_order(model: Any, messages: list[str]) -> np.ndarray:
    raw = model.predict_proba(messages)
    output = np.zeros((len(messages), len(LABELS)), dtype=np.float64)
    for source_index, label in enumerate(model.classes_):
        output[:, LABELS.index(str(label))] = raw[:, source_index]
    return output


def vectorizer(profile: str) -> Any:
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.999,
        max_features=90_000,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=120_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    if profile == "word":
        return word
    if profile == "char":
        return char
    if profile == "word_char":
        word.max_features = 60_000
        char.max_features = 90_000
        return FeatureUnion((("word", word), ("char", char)))
    raise ValueError(f"Unknown vectorizer profile: {profile}")


def linear_configs(search: str) -> list[dict[str, Any]]:
    configs = [
        {"profile": "word", "alpha": 1e-5, "class_weight": "balanced"},
        {"profile": "char", "alpha": 1e-5, "class_weight": "balanced"},
        {"profile": "word_char", "alpha": 1e-5, "class_weight": "balanced"},
    ]
    if search == "full":
        configs.extend(
            [
                {"profile": "word", "alpha": 3e-5, "class_weight": "balanced"},
                {"profile": "char", "alpha": 3e-5, "class_weight": "balanced"},
                {"profile": "word_char", "alpha": 3e-5, "class_weight": "balanced"},
                {"profile": "word_char", "alpha": 1e-4, "class_weight": "balanced"},
                {"profile": "word_char", "alpha": 1e-5, "class_weight": None},
            ]
        )
    return configs


def train_linear_candidates(
    train_messages: list[str],
    train_labels: list[str],
    validation_messages: list[str],
    validation_labels: list[str],
    search: str,
    seed: int,
) -> tuple[Candidate, list[dict[str, Any]]]:
    best: Candidate | None = None
    results: list[dict[str, Any]] = []
    for index, config in enumerate(linear_configs(search), start=1):
        name = f"linear_{config['profile']}_a{config['alpha']:g}_{index}"
        print(f"\n[Linear {index}/{len(linear_configs(search))}] {name}", flush=True)
        started = time.perf_counter()
        classifier = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=config["alpha"],
            class_weight=config["class_weight"],
            max_iter=1500,
            tol=1e-4,
            average=True,
            random_state=seed,
            n_jobs=-1,
        )
        model = Pipeline((("features", vectorizer(config["profile"])), ("classifier", classifier)))
        model.fit(train_messages, train_labels)
        probabilities = probabilities_in_label_order(model, validation_messages)
        threshold, metrics = tune_threshold(probabilities, validation_labels)
        duration = time.perf_counter() - started
        row = {
            "family": "linear_tfidf",
            "name": name,
            "threshold": threshold,
            "training_seconds": duration,
            **config,
            **metrics,
        }
        results.append(row)
        print(
            f"  macro F1={metrics['macro_f1']:.4f}, transaction precision="
            f"{metrics['transaction_precision']:.4f}, threshold={threshold:.3f}"
        )
        candidate = Candidate("linear_tfidf", name, config, threshold, metrics, model)
        if best is None or (
            metrics["safety_score"], metrics["macro_f1"]
        ) > (
            best.validation_metrics["safety_score"], best.validation_metrics["macro_f1"]
        ):
            best = candidate
        else:
            del model
            gc.collect()
    assert best is not None
    return best, results


def fasttext_configs(search: str) -> list[dict[str, Any]]:
    configs = [
        {"data": "regular", "lr": 0.3, "epoch": 15, "dim": 50, "wordNgrams": 2},
        {"data": "balanced", "lr": 0.3, "epoch": 15, "dim": 50, "wordNgrams": 2},
        {"data": "balanced", "lr": 0.6, "epoch": 25, "dim": 100, "wordNgrams": 2},
    ]
    if search == "full":
        configs.extend(
            [
                {"data": "regular", "lr": 0.6, "epoch": 25, "dim": 100, "wordNgrams": 2},
                {"data": "balanced", "lr": 0.2, "epoch": 30, "dim": 100, "wordNgrams": 3},
                {"data": "regular", "lr": 0.8, "epoch": 40, "dim": 100, "wordNgrams": 3},
                {"data": "balanced", "lr": 0.1, "epoch": 50, "dim": 150, "wordNgrams": 2},
                {"data": "regular", "lr": 0.4, "epoch": 20, "dim": 150, "wordNgrams": 1},
            ]
        )
    return configs


def fasttext_probabilities(model: Any, messages: list[str]) -> np.ndarray:
    output = np.zeros((len(messages), len(LABELS)), dtype=np.float64)
    # Calling predict in batches is considerably faster than one message at a time.
    predicted_labels, predicted_probabilities = model.predict(messages, k=len(LABELS))
    for row_index, (labels, probabilities) in enumerate(
        zip(predicted_labels, predicted_probabilities)
    ):
        for label, probability in zip(labels, probabilities):
            friendly = LABEL_FROM_FASTTEXT[str(label)]
            output[row_index, LABELS.index(friendly)] = float(probability)
    return output


def train_fasttext_candidates(
    data_dir: Path,
    validation_messages: list[str],
    validation_labels: list[str],
    search: str,
    seed: int,
) -> tuple[Candidate, list[dict[str, Any]]]:
    best: Candidate | None = None
    results: list[dict[str, Any]] = []
    configs = fasttext_configs(search)
    threads = max(1, (os.cpu_count() or 2) - 1)
    for index, config in enumerate(configs, start=1):
        name = f"fasttext_{config['data']}_{index}"
        train_file = data_dir / (
            "train_balanced.txt" if config["data"] == "balanced" else "train.txt"
        )
        print(f"\n[fastText {index}/{len(configs)}] {name}", flush=True)
        started = time.perf_counter()
        model = fasttext.train_supervised(
            input=str(train_file.resolve()),
            lr=config["lr"],
            epoch=config["epoch"],
            dim=config["dim"],
            wordNgrams=config["wordNgrams"],
            minn=2,
            maxn=5,
            minCount=1,
            bucket=250_000,
            loss="softmax",
            thread=threads,
            verbose=0,
        )
        probabilities = fasttext_probabilities(model, validation_messages)
        threshold, metrics = tune_threshold(probabilities, validation_labels)
        duration = time.perf_counter() - started
        row = {
            "family": "fasttext",
            "name": name,
            "threshold": threshold,
            "training_seconds": duration,
            **config,
            **metrics,
        }
        results.append(row)
        print(
            f"  macro F1={metrics['macro_f1']:.4f}, transaction precision="
            f"{metrics['transaction_precision']:.4f}, threshold={threshold:.3f}"
        )
        candidate = Candidate("fasttext", name, config, threshold, metrics, model)
        if best is None or (
            metrics["safety_score"], metrics["macro_f1"]
        ) > (
            best.validation_metrics["safety_score"], best.validation_metrics["macro_f1"]
        ):
            best = candidate
        else:
            del model
            gc.collect()
    assert best is not None
    return best, results


def write_confusion(path: Path, y_true: list[str], y_pred: list[str]) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=list(LABELS))
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("actual/predicted", *LABELS))
        for label, row in zip(LABELS, matrix):
            writer.writerow((label, *[int(value) for value in row]))


def evaluate_final(
    candidate: Candidate,
    test_messages: list[str],
    test_labels: list[str],
    output_dir: Path,
) -> dict[str, Any]:
    if candidate.family == "fasttext":
        probabilities = fasttext_probabilities(candidate.model, test_messages)
    else:
        probabilities = probabilities_in_label_order(candidate.model, test_messages)
    predictions = apply_threshold(probabilities, candidate.threshold)
    metrics = classification_metrics(test_labels, predictions)
    write_confusion(output_dir / f"{candidate.family}_test_confusion.csv", test_labels, predictions)
    return {
        "family": candidate.family,
        "name": candidate.name,
        "threshold": candidate.threshold,
        **metrics,
    }


def write_results_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("cleaned_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("training_results"))
    parser.add_argument(
        "--search", choices=("quick", "full"), default="quick",
        help="quick tries 3 configurations per family; full tries 8",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_messages, train_labels = read_csv_rows(args.data_dir / "train.csv")
    validation_messages, validation_labels = read_csv_rows(args.data_dir / "validation.csv")
    test_messages, test_labels = read_csv_rows(args.data_dir / "test.csv")
    print(
        f"Loaded {len(train_messages)} train, {len(validation_messages)} validation, "
        f"and {len(test_messages)} test messages."
    )

    linear_best, linear_rows = train_linear_candidates(
        train_messages,
        train_labels,
        validation_messages,
        validation_labels,
        args.search,
        args.seed,
    )
    fasttext_best, fasttext_rows = train_fasttext_candidates(
        args.data_dir,
        validation_messages,
        validation_labels,
        args.search,
        args.seed,
    )

    write_results_csv(args.output_dir / "validation_comparison.csv", linear_rows + fasttext_rows)
    linear_test = evaluate_final(linear_best, test_messages, test_labels, args.output_dir)
    fasttext_test = evaluate_final(fasttext_best, test_messages, test_labels, args.output_dir)

    linear_path = args.output_dir / "best_linear_tfidf.joblib"
    joblib.dump(linear_best.model, linear_path, compress=3)
    fasttext_bin = args.output_dir / "best_fasttext.bin"
    fasttext_best.model.save_model(str(fasttext_bin))

    quantization: dict[str, Any] = {"created": False}
    try:
        fasttext_best.model.quantize(
            input=str((args.data_dir / "train.txt").resolve()),
            retrain=True,
            qnorm=True,
            cutoff=100_000,
        )
        ftz_path = args.output_dir / "best_fasttext.ftz"
        fasttext_best.model.save_model(str(ftz_path))
        quantization = {"created": True, "path": str(ftz_path), "bytes": ftz_path.stat().st_size}
    except (RuntimeError, ValueError) as error:
        quantization = {"created": False, "reason": str(error)}

    selected = max(
        (linear_best, fasttext_best),
        key=lambda item: (
            item.validation_metrics["safety_score"], item.validation_metrics["macro_f1"]
        ),
    )
    summary = {
        "selection_rule": "highest validation safety_score (70% macro F1 + 30% transaction precision)",
        "recommended_family": selected.family,
        "recommended_name": selected.name,
        "linear_validation": linear_best.validation_metrics,
        "linear_test": linear_test,
        "fasttext_validation": fasttext_best.validation_metrics,
        "fasttext_test": fasttext_test,
        "linear_model": {"path": str(linear_path), "bytes": linear_path.stat().st_size},
        "fasttext_model": {"path": str(fasttext_bin), "bytes": fasttext_bin.stat().st_size},
        "fasttext_quantized": quantization,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "scikit_learn": sklearn.__version__,
        },
    }
    (args.output_dir / "FINAL_COMPARISON.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== FINAL TEST COMPARISON ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nResults written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
