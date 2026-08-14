#!/usr/bin/env python3
"""Exhaustive practical search for the best Budget Mentors classifiers.

Search size (default):
  * 812 fastText configurations
  * 120 TF-IDF linear configurations

The mathematical set of possible hyperparameters is infinite. This script instead
tests every combination in a deliberately broad, finite grid. It trains one model
at a time for an 8 GB computer, checkpoints after every candidate, and resumes when
run again. Only the best model from each family is retained; every score/config is
retained in the comparison files.
"""

from __future__ import annotations

import argparse
import csv
import gc
import itertools
import json
import os
import time
from pathlib import Path
from typing import Any, Iterable

try:
    import fasttext
    import joblib
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import SGDClassifier
    from sklearn.pipeline import FeatureUnion, Pipeline
except ImportError as error:
    raise SystemExit(
        f"Missing package: {getattr(error, 'name', error)}\n"
        "Activate .venv and run: python -m pip install -r requirements-training.txt"
    ) from error

from train_and_compare import (
    LABELS,
    classification_metrics,
    fasttext_probabilities,
    probabilities_in_label_order,
    read_csv_rows,
    tune_threshold,
)


FASTTEXT_GRID = {
    "data": ("regular", "balanced"),
    "lr": (0.1, 0.3, 0.6),
    "epoch": (15, 30, 50),
    "dim": (50, 100, 150),
    "wordNgrams": (1, 2, 3),
    "bucket": (100_000, 250_000, 500_000, 1_000_000),
}

# Appended after the original 648 candidates so existing checkpoint keys remain valid.
# 2,000,000 is fastText's default bucket value. The two legacy candidates reproduce
# the previous-laptop winners as closely as possible; supervised fastText defaults to
# no character subwords (minn=0, maxn=0) when these options were not supplied.
FASTTEXT_EXTRA_BUCKET = 2_000_000
LEGACY_FASTTEXT_CONFIGS = (
    {
        "data": "regular",
        "lr": 0.1,
        "epoch": 5,
        "dim": 100,
        "wordNgrams": 1,
        "bucket": 1_000_000,
        "minn": 0,
        "maxn": 0,
        "legacy_reference": "previous_bucket_1m_92.64pct",
    },
    {
        "data": "regular",
        "lr": 0.1,
        "epoch": 50,
        "dim": 150,
        "wordNgrams": 2,
        "bucket": 2_000_000,
        "minn": 0,
        "maxn": 0,
        "legacy_reference": "previous_e50_lr0.1_d150_ngram2_92.65pct",
    },
)

LINEAR_PROFILES = (
    {"name": "word_1_1", "kind": "word", "word_ngram": (1, 1)},
    {"name": "word_1_2", "kind": "word", "word_ngram": (1, 2)},
    {"name": "word_1_3", "kind": "word", "word_ngram": (1, 3)},
    {"name": "char_2_4", "kind": "char", "char_ngram": (2, 4)},
    {"name": "char_3_5", "kind": "char", "char_ngram": (3, 5)},
    {"name": "char_3_6", "kind": "char", "char_ngram": (3, 6)},
    {
        "name": "word_char_standard",
        "kind": "word_char",
        "word_ngram": (1, 2),
        "char_ngram": (3, 5),
    },
    {
        "name": "word_char_wide",
        "kind": "word_char",
        "word_ngram": (1, 3),
        "char_ngram": (2, 5),
    },
)
LINEAR_ALPHAS = (1e-6, 3e-6, 1e-5, 3e-5, 1e-4)
LINEAR_WEIGHTS = ("none", "balanced", "transaction_2x")


def selection_key(metrics: dict[str, Any]) -> tuple[float, float, float]:
    return (
        float(metrics["safety_score"]),
        float(metrics["macro_f1"]),
        float(metrics["transaction_precision"]),
    )


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def load_json(path: Path, default: dict[str, Any]) -> dict[str, Any]:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoints(path: Path) -> dict[str, dict[str, Any]]:
    values: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return values
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                print(f"Ignoring incomplete checkpoint line {line_number}.")
                continue
            values[row["key"]] = row
    return values


def append_checkpoint(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as destination:
        destination.write(json.dumps(row, ensure_ascii=False) + "\n")
        destination.flush()


def fasttext_configs() -> list[dict[str, Any]]:
    names = tuple(FASTTEXT_GRID)
    original = [
        dict(zip(names, values))
        for values in itertools.product(*(FASTTEXT_GRID[name] for name in names))
    ]
    # Test the same complete grid with the default 2M bucket, but append it so the
    # indices of the original 648 checkpointed candidates never change.
    extra_names = tuple(name for name in names if name != "bucket")
    default_bucket = [
        {
            **dict(zip(extra_names, values)),
            "bucket": FASTTEXT_EXTRA_BUCKET,
        }
        for values in itertools.product(*(FASTTEXT_GRID[name] for name in extra_names))
    ]
    return original + default_bucket + list(LEGACY_FASTTEXT_CONFIGS)


def linear_configs() -> list[dict[str, Any]]:
    return [
        {"profile": profile["name"], "alpha": alpha, "class_weight": weight}
        for profile, alpha, weight in itertools.product(
            LINEAR_PROFILES, LINEAR_ALPHAS, LINEAR_WEIGHTS
        )
    ]


def estimated_candidate_costs() -> dict[str, float]:
    """Approximate relative work for deterministic weighted laptop sharding."""

    costs: dict[str, float] = {}
    profile_cost = {
        "word_1_1": 1.0,
        "word_1_2": 1.5,
        "word_1_3": 2.0,
        "char_2_4": 3.0,
        "char_3_5": 3.2,
        "char_3_6": 4.0,
        "word_char_standard": 4.5,
        "word_char_wide": 5.5,
    }
    for index, config in enumerate(linear_configs()):
        costs[f"linear:{index}"] = profile_cost[str(config["profile"])]
    for index, config in enumerate(fasttext_configs()):
        data_factor = 2.6 if config["data"] == "balanced" else 1.0
        ngram_factor = 1.0 + 0.30 * (int(config["wordNgrams"]) - 1)
        bucket_factor = 1.0 + 0.08 * (int(config["bucket"]) / 250_000)
        costs[f"fasttext:{index}"] = (
            data_factor
            * float(config["epoch"])
            * float(config["dim"])
            * ngram_factor
            * bucket_factor
        )
    return costs


def weighted_worker_assignments(weights: list[float]) -> list[set[str]]:
    """Greedily split estimated compute in proportion to worker weights."""

    if not weights or any(weight <= 0 for weight in weights):
        raise ValueError("Worker weights must all be positive numbers")
    assignments = [set() for _ in weights]
    loads = [0.0 for _ in weights]
    candidates = sorted(
        estimated_candidate_costs().items(), key=lambda item: item[1], reverse=True
    )
    for key, cost in candidates:
        # On ties, start the larger/heavier worker with the largest configuration.
        worker = min(
            range(len(weights)), key=lambda i: (loads[i] / weights[i], -weights[i], i)
        )
        assignments[worker].add(key)
        loads[worker] += cost
    return assignments


def profile_by_name(name: str) -> dict[str, Any]:
    return next(profile for profile in LINEAR_PROFILES if profile["name"] == name)


def make_vectorizer(profile: dict[str, Any]) -> Any:
    def word(ngram: tuple[int, int], max_features: int) -> TfidfVectorizer:
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=ngram,
            min_df=2,
            max_df=0.999,
            max_features=max_features,
            sublinear_tf=True,
            strip_accents="unicode",
            dtype=np.float32,
        )

    def char(ngram: tuple[int, int], max_features: int) -> TfidfVectorizer:
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram,
            min_df=2,
            max_features=max_features,
            sublinear_tf=True,
            dtype=np.float32,
        )

    if profile["kind"] == "word":
        return word(tuple(profile["word_ngram"]), 120_000)
    if profile["kind"] == "char":
        return char(tuple(profile["char_ngram"]), 160_000)
    return FeatureUnion(
        (
            ("word", word(tuple(profile["word_ngram"]), 75_000)),
            ("char", char(tuple(profile["char_ngram"]), 110_000)),
        )
    )


def classifier_weight(name: str) -> str | dict[str, float] | None:
    if name == "none":
        return None
    if name == "balanced":
        return "balanced"
    return {"Ignore": 1.0, "Expense": 2.0, "Income": 2.0}


def progress(prefix: str, done: int, total: int, started: float) -> None:
    elapsed = time.perf_counter() - started
    mean = elapsed / max(done, 1)
    remaining = mean * max(total - done, 0)
    print(
        f"{prefix} {done}/{total} complete | elapsed {elapsed / 3600:.2f} h | "
        f"estimated remaining {remaining / 3600:.2f} h",
        flush=True,
    )


def search_linear(
    train_messages: list[str],
    train_labels: list[str],
    validation_messages: list[str],
    validation_labels: list[str],
    output_dir: Path,
    checkpoints: dict[str, dict[str, Any]],
    checkpoint_path: Path,
    seed: int,
    allowed_keys: set[str],
) -> None:
    configs = linear_configs()
    best_meta_path = output_dir / "best_linear_validation.json"
    best_model_path = output_dir / "best_linear_tfidf.joblib"
    best = load_json(best_meta_path, {})
    family_keys = {key for key in allowed_keys if key.startswith("linear:")}
    family_done = sum(key in checkpoints for key in family_keys)
    started = time.perf_counter()
    progress("Linear", family_done, len(family_keys), started)

    for profile in LINEAR_PROFILES:
        pending = [
            (index, config)
            for index, config in enumerate(configs)
            if config["profile"] == profile["name"]
            and f"linear:{index}" in family_keys
            and f"linear:{index}" not in checkpoints
        ]
        if not pending:
            continue
        print(f"\nBuilding TF-IDF features once for profile: {profile['name']}", flush=True)
        features = make_vectorizer(profile)
        train_matrix = features.fit_transform(train_messages)
        validation_matrix = features.transform(validation_messages)

        for index, config in pending:
            key = f"linear:{index}"
            model_started = time.perf_counter()
            classifier = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=float(config["alpha"]),
                class_weight=classifier_weight(str(config["class_weight"])),
                max_iter=2500,
                tol=5e-5,
                average=True,
                random_state=seed,
                n_jobs=-1,
            )
            classifier.fit(train_matrix, train_labels)
            raw = classifier.predict_proba(validation_matrix)
            probabilities = np.zeros((len(validation_labels), len(LABELS)), dtype=np.float64)
            for source_index, label in enumerate(classifier.classes_):
                probabilities[:, LABELS.index(str(label))] = raw[:, source_index]
            threshold, metrics = tune_threshold(probabilities, validation_labels)
            row = {
                "key": key,
                "family": "linear_tfidf",
                "config": config,
                "threshold": threshold,
                "training_seconds": time.perf_counter() - model_started,
                **metrics,
            }
            append_checkpoint(checkpoint_path, row)
            checkpoints[key] = row
            family_done += 1
            if not best or selection_key(row) > selection_key(best):
                pipeline = Pipeline((("features", features), ("classifier", classifier)))
                joblib.dump(pipeline, best_model_path, compress=3)
                best = row
                atomic_json(best_meta_path, best)
                print(
                    f"  New best linear model: {config} | macro F1={metrics['macro_f1']:.4f} "
                    f"| transaction precision={metrics['transaction_precision']:.4f}",
                    flush=True,
                )
            progress("Linear", family_done, len(family_keys), started)
            del classifier, raw, probabilities
            gc.collect()
        del features, train_matrix, validation_matrix
        gc.collect()


def search_fasttext(
    data_dir: Path,
    validation_messages: list[str],
    validation_labels: list[str],
    output_dir: Path,
    checkpoints: dict[str, dict[str, Any]],
    checkpoint_path: Path,
    allowed_keys: set[str],
) -> None:
    configs = fasttext_configs()
    best_meta_path = output_dir / "best_fasttext_validation.json"
    best_model_path = output_dir / "best_fasttext.bin"
    best = load_json(best_meta_path, {})
    family_keys = {key for key in allowed_keys if key.startswith("fasttext:")}
    family_done = sum(key in checkpoints for key in family_keys)
    started = time.perf_counter()
    threads = max(1, (os.cpu_count() or 2) - 1)
    progress("fastText", family_done, len(family_keys), started)

    for index, config in enumerate(configs):
        key = f"fasttext:{index}"
        if key not in family_keys:
            continue
        if key in checkpoints:
            continue
        model_started = time.perf_counter()
        filename = "train_balanced.txt" if config["data"] == "balanced" else "train.txt"
        model = fasttext.train_supervised(
            input=str((data_dir / filename).resolve()),
            lr=float(config["lr"]),
            epoch=int(config["epoch"]),
            dim=int(config["dim"]),
            wordNgrams=int(config["wordNgrams"]),
            bucket=int(config["bucket"]),
            minn=int(config.get("minn", 2)),
            maxn=int(config.get("maxn", 5)),
            minCount=1,
            loss="softmax",
            thread=threads,
            verbose=0,
        )
        probabilities = fasttext_probabilities(model, validation_messages)
        threshold, metrics = tune_threshold(probabilities, validation_labels)
        row = {
            "key": key,
            "family": "fasttext",
            "config": config,
            "threshold": threshold,
            "training_seconds": time.perf_counter() - model_started,
            **metrics,
        }
        append_checkpoint(checkpoint_path, row)
        checkpoints[key] = row
        family_done += 1
        if not best or selection_key(row) > selection_key(best):
            model.save_model(str(best_model_path))
            best = row
            atomic_json(best_meta_path, best)
            print(
                f"  New best fastText model: {config} | macro F1={metrics['macro_f1']:.4f} "
                f"| transaction precision={metrics['transaction_precision']:.4f}",
                flush=True,
            )
        progress("fastText", family_done, len(family_keys), started)
        del model, probabilities
        gc.collect()


def thresholded_predictions(
    probabilities: np.ndarray, expense_threshold: float, income_threshold: float
) -> list[str]:
    top = probabilities.argmax(axis=1)
    output: list[str] = []
    thresholds = {"Expense": expense_threshold, "Income": income_threshold}
    for row_index, class_index in enumerate(top):
        label = LABELS[int(class_index)]
        if label != "Ignore" and probabilities[row_index, class_index] < thresholds[label]:
            label = "Ignore"
        output.append(label)
    return output


def tune_two_thresholds(
    probabilities: np.ndarray, labels: list[str]
) -> tuple[float, float, dict[str, float]]:
    best: tuple[float, float, dict[str, float]] | None = None
    values = np.arange(0.30, 0.951, 0.025)
    for expense_threshold in values:
        for income_threshold in values:
            metrics = classification_metrics(
                labels,
                thresholded_predictions(
                    probabilities, float(expense_threshold), float(income_threshold)
                ),
            )
            if best is None or selection_key(metrics) > selection_key(best[2]):
                best = (float(expense_threshold), float(income_threshold), metrics)
    assert best is not None
    return best


def write_comparison(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    flattened: list[dict[str, Any]] = []
    for row in rows:
        flat = {key: value for key, value in row.items() if key != "config"}
        flat.update({f"config_{key}": value for key, value in row.get("config", {}).items()})
        flattened.append(flat)
    fields = sorted({key for row in flattened for key in row})
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(sorted(flattened, key=lambda row: row["safety_score"], reverse=True))


def evaluate_final(
    data_dir: Path, output_dir: Path, checkpoints: dict[str, dict[str, Any]]
) -> None:
    validation_messages, validation_labels = read_csv_rows(data_dir / "validation.csv")
    test_messages, test_labels = read_csv_rows(data_dir / "test.csv")
    final: dict[str, Any] = {
        "selection_rule": "highest validation safety score; separate Expense/Income thresholds",
        "candidate_count": len(checkpoints),
        "families": {},
    }

    linear_model = joblib.load(output_dir / "best_linear_tfidf.joblib")
    linear_validation_probabilities = probabilities_in_label_order(linear_model, validation_messages)
    le, li, linear_validation = tune_two_thresholds(
        linear_validation_probabilities, validation_labels
    )
    linear_test_probabilities = probabilities_in_label_order(linear_model, test_messages)
    linear_predictions = thresholded_predictions(linear_test_probabilities, le, li)
    final["families"]["linear_tfidf"] = {
        "best_config": load_json(output_dir / "best_linear_validation.json", {}),
        "expense_threshold": le,
        "income_threshold": li,
        "validation": linear_validation,
        "test": classification_metrics(test_labels, linear_predictions),
        "model_path": str(output_dir / "best_linear_tfidf.joblib"),
        "model_bytes": (output_dir / "best_linear_tfidf.joblib").stat().st_size,
    }
    del linear_model, linear_validation_probabilities, linear_test_probabilities
    gc.collect()

    fasttext_model = fasttext.load_model(str(output_dir / "best_fasttext.bin"))
    fasttext_validation_probabilities = fasttext_probabilities(
        fasttext_model, validation_messages
    )
    fe, fi, fasttext_validation = tune_two_thresholds(
        fasttext_validation_probabilities, validation_labels
    )
    fasttext_test_probabilities = fasttext_probabilities(fasttext_model, test_messages)
    fasttext_predictions = thresholded_predictions(fasttext_test_probabilities, fe, fi)
    fasttext_result = {
        "best_config": load_json(output_dir / "best_fasttext_validation.json", {}),
        "expense_threshold": fe,
        "income_threshold": fi,
        "validation": fasttext_validation,
        "test": classification_metrics(test_labels, fasttext_predictions),
        "model_path": str(output_dir / "best_fasttext.bin"),
        "model_bytes": (output_dir / "best_fasttext.bin").stat().st_size,
    }

    best_fasttext_config = fasttext_result["best_config"]["config"]
    quantized_path = output_dir / "best_fasttext.ftz"
    quantized_train = (
        "train_balanced.txt" if best_fasttext_config["data"] == "balanced" else "train.txt"
    )
    try:
        fasttext_model.quantize(
            input=str((data_dir / quantized_train).resolve()),
            retrain=True,
            qnorm=True,
            cutoff=100_000,
        )
        fasttext_model.save_model(str(quantized_path))
        quantized_validation_probabilities = fasttext_probabilities(
            fasttext_model, validation_messages
        )
        qe, qi, quantized_validation = tune_two_thresholds(
            quantized_validation_probabilities, validation_labels
        )
        quantized_test_probabilities = fasttext_probabilities(fasttext_model, test_messages)
        quantized_predictions = thresholded_predictions(
            quantized_test_probabilities, qe, qi
        )
        fasttext_result["quantized"] = {
            "expense_threshold": qe,
            "income_threshold": qi,
            "validation": quantized_validation,
            "test": classification_metrics(test_labels, quantized_predictions),
            "model_path": str(quantized_path),
            "model_bytes": quantized_path.stat().st_size,
        }
    except (RuntimeError, ValueError) as error:
        fasttext_result["quantized"] = {"created": False, "reason": str(error)}
    final["families"]["fasttext"] = fasttext_result

    recommended = max(
        ("linear_tfidf", "fasttext"),
        key=lambda family: selection_key(final["families"][family]["validation"]),
    )
    final["recommended_family"] = recommended
    atomic_json(output_dir / "FINAL_EXHAUSTIVE_COMPARISON.json", final)
    print("\n=== EXHAUSTIVE SEARCH FINISHED ===")
    print(json.dumps(final, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("cleaned_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("exhaustive_results"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--worker",
        type=int,
        help="One-based worker number for multi-laptop training (for example 1 or 2).",
    )
    parser.add_argument(
        "--worker-weights",
        help="Comma-separated relative capacities, for example 1,2 for 8 GB and 16 GB.",
    )
    parser.add_argument(
        "--order",
        choices=("linear-first", "fasttext-first"),
        default="linear-first",
        help="Both families always run; this only selects which is trained first.",
    )
    args = parser.parse_args()
    if (args.worker is None) != (args.worker_weights is None):
        parser.error("--worker and --worker-weights must be supplied together")

    all_keys = set(estimated_candidate_costs())
    worker_weights: list[float] | None = None
    if args.worker is not None:
        try:
            worker_weights = [
                float(value.strip()) for value in args.worker_weights.split(",")
            ]
        except ValueError:
            parser.error("--worker-weights must contain numbers such as 1,2")
        if not 1 <= args.worker <= len(worker_weights):
            parser.error(f"--worker must be between 1 and {len(worker_weights)}")
        assignments = weighted_worker_assignments(worker_weights)
        allowed_keys = assignments[args.worker - 1]
        if args.output_dir == Path("exhaustive_results"):
            args.output_dir = Path(f"exhaustive_results_worker{args.worker}")
    else:
        allowed_keys = all_keys

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "candidate_checkpoints.jsonl"
    checkpoints = load_checkpoints(checkpoint_path)

    train_messages, train_labels = read_csv_rows(args.data_dir / "train.csv")
    validation_messages, validation_labels = read_csv_rows(args.data_dir / "validation.csv")
    print(
        f"Deep search: {len(linear_configs())} linear + {len(fasttext_configs())} fastText "
        f"= {len(linear_configs()) + len(fasttext_configs())} candidates."
    )
    local_complete = len(set(checkpoints) & allowed_keys)
    if args.worker is not None:
        linear_local = sum(key.startswith("linear:") for key in allowed_keys)
        fasttext_local = sum(key.startswith("fasttext:") for key in allowed_keys)
        print(
            f"Worker {args.worker}/{len(worker_weights)} assignment: {linear_local} linear + "
            f"{fasttext_local} fastText = {len(allowed_keys)} candidates."
        )
    print(
        f"Already complete for this worker: {local_complete}. "
        "Re-run the same command to resume safely."
    )

    linear_args = (
        train_messages,
        train_labels,
        validation_messages,
        validation_labels,
        args.output_dir,
        checkpoints,
        checkpoint_path,
        args.seed,
        allowed_keys,
    )
    fasttext_args = (
        args.data_dir,
        validation_messages,
        validation_labels,
        args.output_dir,
        checkpoints,
        checkpoint_path,
        allowed_keys,
    )
    if args.order == "linear-first":
        search_linear(*linear_args)
        search_fasttext(*fasttext_args)
    else:
        search_fasttext(*fasttext_args)
        search_linear(*linear_args)

    completed_allowed = set(checkpoints) & allowed_keys
    if completed_allowed != allowed_keys:
        raise RuntimeError(
            f"Only {len(completed_allowed)} of {len(allowed_keys)} assigned candidates completed."
        )
    local_rows = [checkpoints[key] for key in allowed_keys]
    if args.worker is not None:
        write_comparison(args.output_dir / "SHARD_MODEL_COMPARISON.csv", local_rows)
        shard_summary = {
            "worker": args.worker,
            "worker_weights": worker_weights,
            "completed_candidates": len(completed_allowed),
            "linear_candidates": sum(key.startswith("linear:") for key in allowed_keys),
            "fasttext_candidates": sum(key.startswith("fasttext:") for key in allowed_keys),
            "checkpoint_file": str(checkpoint_path),
        }
        atomic_json(args.output_dir / "SHARD_COMPLETE.json", shard_summary)
        print("\n=== WORKER SHARD FINISHED ===")
        print(json.dumps(shard_summary, indent=2))
        print("Copy this entire results folder to the main laptop, then run the merge script.")
    else:
        write_comparison(args.output_dir / "ALL_MODEL_COMPARISON.csv", local_rows)
        evaluate_final(args.data_dir, args.output_dir, checkpoints)


if __name__ == "__main__":
    main()
