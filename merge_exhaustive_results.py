#!/usr/bin/env python3
"""Merge completed laptop shards and perform the one final test evaluation."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from exhaustive_model_search import (
    atomic_json,
    estimated_candidate_costs,
    evaluate_final,
    load_checkpoints,
    selection_key,
    write_comparison,
)


FAMILY_FILES = {
    "linear_tfidf": (
        "best_linear_validation.json",
        "best_linear_tfidf.joblib",
    ),
    "fasttext": (
        "best_fasttext_validation.json",
        "best_fasttext.bin",
    ),
}


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shards",
        type=Path,
        nargs="+",
        required=True,
        help="Completed worker result directories.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("cleaned_data"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("exhaustive_results_merged")
    )
    args = parser.parse_args()

    resolved_output = args.output_dir.resolve()
    if any(shard.resolve() == resolved_output for shard in args.shards):
        parser.error("The merged output directory must differ from every shard directory")

    expected_keys = set(estimated_candidate_costs())
    merged: dict[str, dict[str, Any]] = {}
    shard_rows: dict[Path, dict[str, dict[str, Any]]] = {}
    for shard in args.shards:
        complete_path = shard / "SHARD_COMPLETE.json"
        checkpoint_path = shard / "candidate_checkpoints.jsonl"
        if not complete_path.exists():
            raise SystemExit(f"Shard is not marked complete: {shard}")
        if not checkpoint_path.exists():
            raise SystemExit(f"Checkpoint file is missing: {checkpoint_path}")
        rows = load_checkpoints(checkpoint_path)
        shard_rows[shard] = rows
        for key, row in rows.items():
            if key in merged and merged[key] != row:
                raise SystemExit(f"Conflicting duplicate candidate found: {key}")
            merged[key] = row

    missing = expected_keys - set(merged)
    unexpected = set(merged) - expected_keys
    if missing or unexpected:
        raise SystemExit(
            f"Cannot merge: missing {len(missing)} candidates and found "
            f"{len(unexpected)} unexpected candidates."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    merged_checkpoint = args.output_dir / "candidate_checkpoints.jsonl"
    with merged_checkpoint.open("w", encoding="utf-8", newline="\n") as destination:
        for key in sorted(merged):
            destination.write(json.dumps(merged[key], ensure_ascii=False) + "\n")
    write_comparison(args.output_dir / "ALL_MODEL_COMPARISON.csv", merged.values())

    selected_sources: dict[str, str] = {}
    for family, (metadata_name, model_name) in FAMILY_FILES.items():
        family_rows = [row for row in merged.values() if row["family"] == family]
        global_best = max(family_rows, key=selection_key)
        source_shard: Path | None = None
        for shard in args.shards:
            metadata_path = shard / metadata_name
            model_path = shard / model_name
            if not metadata_path.exists() or not model_path.exists():
                continue
            if read_json(metadata_path)["key"] == global_best["key"]:
                source_shard = shard
                break
        if source_shard is None:
            raise SystemExit(
                f"The best {family} score exists, but its saved model was not found."
            )
        shutil.copy2(source_shard / model_name, args.output_dir / model_name)
        atomic_json(args.output_dir / metadata_name, global_best)
        selected_sources[family] = str(source_shard.resolve())

    merge_summary = {
        "merged_candidates": len(merged),
        "shards": [str(shard.resolve()) for shard in args.shards],
        "selected_model_sources": selected_sources,
    }
    atomic_json(args.output_dir / "MERGE_SUMMARY.json", merge_summary)
    print(f"Verified and merged all {len(merged)} candidates.")
    evaluate_final(args.data_dir, args.output_dir, merged)


if __name__ == "__main__":
    main()
