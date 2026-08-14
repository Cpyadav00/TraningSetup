#!/usr/bin/env python3
"""Clean and split the Budget Mentors message classification dataset.

This script uses only Python's standard library.  It never changes the source CSV.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path


LABELS = ("Ignore", "Expense", "Income")
LABEL_LOOKUP = {label.lower(): label for label in LABELS}
SPLITS = (("train", 0.80), ("validation", 0.10), ("test", 0.10))

SCRIPT_STYLE_RE = re.compile(r"(?is)<(?:script|style)\b[^>]*>.*?</(?:script|style)>")
TAG_RE = re.compile(r"(?s)<[^>]+>")
SPACE_RE = re.compile(r"\s+")
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
PLACEHOLDER_RE = re.compile(r"<\s*([a-zA-Z][a-zA-Z0-9_-]*)\s*>")

PLACEHOLDER_ALIASES = {
    "acct": "ACCOUNT",
    "acc": "ACCOUNT",
    "txn": "REFERENCE",
    "txn_id": "REFERENCE",
    "ref": "REFERENCE",
    "ref4": "REFERENCE",
    "merchant_ref": "REFERENCE",
    "upi_id": "UPI_ID",
    "bal": "BALANCE",
}

# The order is important: structured values are replaced before generic numbers.
DYNAMIC_PATTERNS = (
    (
        "URL",
        re.compile(
            r"(?i)\b(?:https?://|www\.)\S+|(?<![@\w])[a-z0-9-]+"
            r"(?:\.[a-z0-9-]+)+\.[a-z]{2,}(?:/\S*)?"
        ),
    ),
    ("EMAIL", re.compile(r"(?i)\b[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?91[-\s]?)?[6-9]\d{9}(?!\w)")),
    (
        "DATE",
        re.compile(
            r"(?ix)\b(?:\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|"
            r"\d{1,2}[-/.]\d{1,2}(?:[-/.]\d{2,4})?|"
            r"\d{1,2}(?:st|nd|rd|th)?[\s-]+(?:jan(?:uary)?|feb(?:ruary)?|"
            r"mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|"
            r"sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
            r"(?:[\s,-]+\d{2,4})?)\b"
        ),
    ),
    ("TIME", re.compile(r"(?i)\b(?:[01]?\d|2[0-3]):[0-5]\d(?:\s*[ap]m)?\b")),
    (
        "ACCOUNT",
        re.compile(
            r"(?i)\b(?:a/c|acct|account)(?:\s*(?:no|number))?\s*[:#-]?\s*"
            r"(?:[x*]+\s*)?[a-z0-9-]{4,}\b"
        ),
    ),
    ("ACCOUNT", re.compile(r"(?i)(?<!\w)(?:x{2,}|\*{2,})\d{2,8}(?!\w)")),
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
)


def normalize_placeholder(match: re.Match[str]) -> str:
    raw = match.group(1).lower().replace("-", "_")
    name = PLACEHOLDER_ALIASES.get(raw, raw.upper())
    return f" <{name}> "


def clean_message(value: str, max_chars: int = 6000) -> str:
    """Create the exact text used for grouping, training, and inference."""

    text = unicodedata.normalize("NFKC", value.replace("\ufeff", " "))
    text = html.unescape(text)
    text = SCRIPT_STYLE_RE.sub(" ", text)
    text = TAG_RE.sub(" ", text)
    text = CONTROL_RE.sub(" ", text)
    text = PLACEHOLDER_RE.sub(normalize_placeholder, text)
    for name, pattern in DYNAMIC_PATTERNS:
        text = pattern.sub(f" <{name}> ", text)
    text = SPACE_RE.sub(" ", text).strip().lower()

    # Keep both ends: transaction details may be in an email header or footer.
    if len(text) > max_chars:
        first = int(max_chars * 0.75)
        text = f"{text[:first]} <truncated> {text[-(max_chars - first):]}"
        text = SPACE_RE.sub(" ", text).strip()
    return text


def read_source(path: Path) -> tuple[list[tuple[str, str, int]], Counter[str]]:
    rows: list[tuple[str, str, int]] = []
    rejected: Counter[str] = Counter()
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        for line_number, fields in enumerate(csv.reader(source), start=1):
            if not fields or all(not field.strip() for field in fields):
                rejected["blank_row"] += 1
                continue
            if len(fields) < 2:
                rejected["missing_label"] += 1
                continue
            raw_message = ",".join(fields[:-1]).strip()
            raw_label = fields[-1].strip()
            if line_number == 1 and raw_label.lower() in {"label", "class", "category"}:
                continue
            label = LABEL_LOOKUP.get(raw_label.lower())
            if label is None:
                rejected["unknown_label"] += 1
                continue
            message = clean_message(raw_message)
            if not message:
                rejected["empty_after_cleaning"] += 1
                continue
            rows.append((message, label, line_number))
    return rows, rejected


def deduplicate(
    rows: list[tuple[str, str, int]],
) -> tuple[list[tuple[str, str]], list[dict[str, object]], int]:
    grouped: dict[str, Counter[str]] = defaultdict(Counter)
    first_line: dict[str, int] = {}
    for message, label, line_number in rows:
        grouped[message][label] += 1
        first_line.setdefault(message, line_number)

    clean_rows: list[tuple[str, str]] = []
    conflicts: list[dict[str, object]] = []
    duplicate_count = 0
    for message, counts in grouped.items():
        total = sum(counts.values())
        duplicate_count += total - 1
        if len(counts) > 1:
            conflicts.append(
                {
                    "first_source_line": first_line[message],
                    "message": message,
                    **{f"count_{label.lower()}": counts[label] for label in LABELS},
                }
            )
            continue
        clean_rows.append((message, next(iter(counts))))
    return clean_rows, conflicts, duplicate_count


def stratified_split(
    rows: list[tuple[str, str]], seed: int
) -> dict[str, list[tuple[str, str]]]:
    rng = random.Random(seed)
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row[1]].append(row)
    result = {name: [] for name, _ in SPLITS}
    for label in LABELS:
        items = grouped[label]
        rng.shuffle(items)
        train_size = round(len(items) * SPLITS[0][1])
        validation_size = round(len(items) * SPLITS[1][1])
        sizes = (train_size, validation_size, len(items) - train_size - validation_size)
        start = 0
        for (name, _), size in zip(SPLITS, sizes):
            result[name].extend(items[start : start + size])
            start += size
    for values in result.values():
        rng.shuffle(values)
    return result


def write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(("message", "label"))
        writer.writerows(rows)


def write_fasttext(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as destination:
        for message, label in rows:
            destination.write(f"__label__{label.lower()} {message}\n")


def balanced_rows(rows: list[tuple[str, str]], seed: int) -> list[tuple[str, str]]:
    """Upsample minority training classes; validation and test remain untouched."""

    rng = random.Random(seed)
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row[1]].append(row)
    target = max(len(values) for values in grouped.values())
    output: list[tuple[str, str]] = []
    for label in LABELS:
        values = grouped[label]
        output.extend(values)
        output.extend(rng.choice(values) for _ in range(target - len(values)))
    rng.shuffle(output)
    return output


def counts(rows: list[tuple[str, str]]) -> dict[str, int]:
    values = Counter(label for _, label in rows)
    return {label: values[label] for label in LABELS}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("datasetn.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("cleaned_data"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows, rejected = read_source(args.input)
    unique_rows, conflicts, duplicate_count = deduplicate(rows)
    splits = stratified_split(unique_rows, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    write_csv(args.output_dir / "cleaned_dataset.csv", unique_rows)
    for name, _ in SPLITS:
        write_csv(args.output_dir / f"{name}.csv", splits[name])
        write_fasttext(args.output_dir / f"{name}.txt", splits[name])
    balanced = balanced_rows(splits["train"], args.seed)
    write_fasttext(args.output_dir / "train_balanced.txt", balanced)

    conflict_path = args.output_dir / "conflicting_labels.csv"
    with conflict_path.open("w", encoding="utf-8", newline="") as destination:
        fields = ["first_source_line", "message"] + [
            f"count_{label.lower()}" for label in LABELS
        ]
        writer = csv.DictWriter(destination, fieldnames=fields)
        writer.writeheader()
        writer.writerows(conflicts)

    split_hashes = {
        name: {hashlib.sha256(message.encode("utf-8")).hexdigest() for message, _ in values}
        for name, values in splits.items()
    }
    overlaps = {
        "train_validation": len(split_hashes["train"] & split_hashes["validation"]),
        "train_test": len(split_hashes["train"] & split_hashes["test"]),
        "validation_test": len(split_hashes["validation"] & split_hashes["test"]),
    }
    summary = {
        "source": str(args.input.resolve()),
        "source_valid_rows": len(rows),
        "source_counts": counts([(message, label) for message, label, _ in rows]),
        "duplicates_removed": duplicate_count,
        "conflicting_messages_removed": len(conflicts),
        "rejected_rows": dict(rejected),
        "cleaned_unique_rows": len(unique_rows),
        "cleaned_counts": counts(unique_rows),
        "split_counts": {name: counts(values) for name, values in splits.items()},
        "split_sizes": {name: len(values) for name, values in splits.items()},
        "split_overlap": overlaps,
        "balanced_train_size": len(balanced),
        "seed": args.seed,
    }
    (args.output_dir / "cleaning_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"\nClean files written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
