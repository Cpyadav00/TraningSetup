#!/usr/bin/env python3
"""Prepare a stratified FastText dataset from a message/label CSV file."""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


SPLIT_RATIOS = (0.80, 0.10, 0.10)
SPLIT_NAMES = ("train", "validation", "test")

# Structured values are replaced before broader numeric patterns.
REPLACEMENTS = (
    (
        "URL",
        re.compile(
            r"(?i)\b(?:https?://|www\.)\S+|(?<![@\w])[a-z0-9-]+"
            r"(?:\.[a-z0-9-]+)*\.[a-z]{2,}"
            r"(?:/[\w\-./?%&=+#~:]*)?"
        ),
    ),
    (
        "DATE",
        re.compile(
            r"(?ix)\b(?:"
            r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|"
            r"\d{1,2}[-/.]\d{1,2}(?:[-/.]\d{2,4})?|"
            r"\d{1,2}(?:st|nd|rd|th)?[\s-]+"
            r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
            r"jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|"
            r"dec(?:ember)?)(?:[\s,-]+\d{2,4})?"
            r")\b"
        ),
    ),
    (
        "PHONE",
        re.compile(r"(?<!\w)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\w)"),
    ),
    (
        "ACCOUNT",
        re.compile(
            r"(?i)\b(?:a/c|acct|account)(?:\s*(?:no|number))?\s*[:#-]?\s*"
            r"(?:[x*]+\s*)?[a-z0-9-]{4,}\b"
        ),
    ),
    (
        "ACCOUNT",
        re.compile(r"(?i)(?<!\w)(?:x{2,}|\*{2,})\d{2,6}(?!\w)"),
    ),
    (
        "REFERENCE",
        re.compile(
            r"(?i)\b(?:utr|rrn|ref(?:erence)?|txn|transaction|order|customer|loan)"
            r"(?:\s*(?:id|no|num|number))?\s*[:#-]?\s*[a-z0-9][a-z0-9/-]{3,}\b"
        ),
    ),
    (
        "AMOUNT",
        re.compile(
            r"(?i)(?<!\w)(?:rs\.?|inr|₹|\$|usd)\s*\d[\d,]*(?:\.\d+)?"
            r"|(?<!\w)\d[\d,]*(?:\.\d+)?\s*(?:rs\.?|inr|₹|/-)(?!\w)"
        ),
    ),
    (
        "AMOUNT",
        re.compile(
            r"(?i)\b(?:amount|amt|balance|bal)\s*(?:of|is|:|-)?\s*"
            r"\d[\d,]*(?:\.\d+)?\b"
        ),
    ),
)

PLACEHOLDER_RE = re.compile(
    r"(?i)<\s*(amount|date|account|acct|url|phone|reference|ref|txn_id)\s*>"
)
PLACEHOLDER_NAMES = {
    "acct": "ACCOUNT",
    "ref": "REFERENCE",
    "txn_id": "REFERENCE",
}
WHITESPACE_RE = re.compile(r"\s+")


def preprocess_message(message: str) -> str:
    """Replace dynamic values while retaining the surrounding meaningful text."""

    text = message.replace("\ufeff", " ")

    def normalize_placeholder(match: re.Match[str]) -> str:
        name = match.group(1).lower()
        return f" <{PLACEHOLDER_NAMES.get(name, name.upper())}> "

    text = PLACEHOLDER_RE.sub(normalize_placeholder, text)
    for placeholder, pattern in REPLACEMENTS:
        text = pattern.sub(f" <{placeholder}> ", text)

    # FastText expects exactly one training example per physical line.
    return WHITESPACE_RE.sub(" ", text).strip()


def read_rows(path: Path) -> list[tuple[str, str]]:
    """Read headerless CSV rows, allowing unquoted commas inside messages."""

    rows: list[tuple[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        for line_number, fields in enumerate(csv.reader(source), start=1):
            if not fields or all(not value.strip() for value in fields):
                continue
            if len(fields) < 2:
                raise ValueError(f"Line {line_number} does not contain a label column")

            message = ",".join(fields[:-1]).strip()
            label = fields[-1].strip()

            if line_number == 1 and label.lower() in {"label", "class", "category"}:
                continue
            if not message or not label:
                raise ValueError(f"Line {line_number} has a blank message or label")
            rows.append((message, label))

    if not rows:
        raise ValueError(f"No data rows were found in {path}")
    return rows


def _split_targets(total: int) -> list[int]:
    train = round(total * SPLIT_RATIOS[0])
    validation = round(total * SPLIT_RATIOS[1])
    return [train, validation, total - train - validation]


def _allocation_by_label(label_counts: dict[str, int]) -> dict[str, list[int]]:
    """Allocate integer split sizes while matching global and per-label ratios."""

    allocation = {
        label: [math.floor(count * ratio) for ratio in SPLIT_RATIOS]
        for label, count in label_counts.items()
    }
    targets = _split_targets(sum(label_counts.values()))
    deficits = [
        targets[index] - sum(parts[index] for parts in allocation.values())
        for index in range(len(SPLIT_NAMES))
    ]

    candidates: list[tuple[float, str, int]] = []
    for label, count in label_counts.items():
        missing_for_label = count - sum(allocation[label])
        fractions = [count * ratio - allocation[label][i] for i, ratio in enumerate(SPLIT_RATIOS)]
        for _ in range(missing_for_label):
            eligible = [i for i, deficit in enumerate(deficits) if deficit > 0]
            split_index = max(eligible, key=lambda i: (fractions[i], deficits[i], -i))
            candidates.append((fractions[split_index], label, split_index))
            allocation[label][split_index] += 1
            deficits[split_index] -= 1
            fractions[split_index] = -1.0

    if any(deficits):
        raise RuntimeError(f"Could not allocate requested split sizes: {deficits}")
    return allocation


def stratified_split(
    rows: Iterable[tuple[str, str]], seed: int
) -> dict[str, list[tuple[str, str]]]:
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row[1]].append(row)

    rng = random.Random(seed)
    counts = {label: len(items) for label, items in grouped.items()}
    allocation = _allocation_by_label(counts)
    splits = {name: [] for name in SPLIT_NAMES}

    for label in sorted(grouped):
        items = grouped[label]
        rng.shuffle(items)
        start = 0
        for name, size in zip(SPLIT_NAMES, allocation[label]):
            splits[name].extend(items[start : start + size])
            start += size

    for items in splits.values():
        rng.shuffle(items)
    return splits


def fasttext_label(label: str) -> str:
    normalized = re.sub(r"\s+", "_", label.strip())
    if not normalized:
        raise ValueError("FastText labels cannot be blank")
    return f"__label__{normalized}"


def write_split(path: Path, rows: Iterable[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as destination:
        for message, label in rows:
            destination.write(f"{fasttext_label(label)} {preprocess_message(message)}\n")


def print_counts(name: str, rows: list[tuple[str, str]]) -> None:
    counts = Counter(label for _, label in rows)
    print(f"{name}: {len(rows)}")
    for label in sorted(counts):
        print(f"  {label}: {counts[label]}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=Path("dataset.csv"),
        help="Input CSV path (default: dataset.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory for train.txt, validation.txt, and test.txt",
    )
    parser.add_argument("--seed", type=int, default=42, help="Shuffle seed (default: 42)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_rows(args.input)
    splits = stratified_split(rows, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for name in SPLIT_NAMES:
        output_path = args.output_dir / f"{name}.txt"
        write_split(output_path, splits[name])
        print_counts(name, splits[name])


if __name__ == "__main__":
    main()
