"""Read-only summary of the local SciClaimEval development and test releases."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def load_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        records = json.load(stream)
    if not isinstance(records, list) or not all(isinstance(row, dict) for row in records):
        raise ValueError(f"Expected a JSON array of objects in {path}")
    return records


def counts(records: Iterable[dict[str, Any]], field: str) -> Counter[str]:
    return Counter(str(row.get(field) or "<missing>") for row in records)


def format_counts(counter: Counter[Any]) -> str:
    return ", ".join(f"{key}={value}" for key, value in sorted(counter.items()))


def pair_stats(records: list[dict[str, Any]]) -> tuple[str, Counter[int]]:
    if all("claim_id_pair" in row for row in records):
        sentinel_values = {"", "no pair", "none", "n/a", "na"}
        keys = []
        for index, row in enumerate(records):
            pair_id = str(row.get("claim_id_pair") or "").strip()
            if pair_id.lower() in sentinel_values:
                keys.append(f"singleton:{row.get('claim_id') or index}")
            else:
                keys.append(f"pair:{pair_id}")
        return "claim_id_pair", Counter(Counter(keys).values())

    groups = Counter(str(row.get("claim") or "<missing>") for row in records)
    return "claim", Counter(groups.values())


def print_summary(split: str, task: int, path: Path) -> None:
    records = load_records(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"\n{split.upper()} - Subtask {task}")
    print(f"  file: {path.resolve()}")
    print(f"  sha256: {digest}")
    print(f"  records: {len(records)}")
    paper_ids = {row.get("paper_id") or row.get("paper_path") for row in records}
    paper_ids.discard(None)
    paper_ids.discard("")
    print(f"  papers: {len(paper_ids)}")
    print(f"  evidence types: {format_counts(counts(records, 'evi_type'))}")
    print(f"  domains: {format_counts(counts(records, 'domain'))}")
    print(f"  context usage: {format_counts(counts(records, 'use_context'))}")
    print(f"  labels: {format_counts(counts(records, 'label'))}")

    if task == 1:
        key_field, sizes = pair_stats(records)
        print(f"  pair grouping key: {key_field}")
        print(f"  group sizes: {format_counts(sizes)}")
        print(f"  paired groups: {sizes[2]}")
        print(f"  singleton groups: {sizes[1]}")
        source_suffixes = Counter(
            Path(str(row["evi_path_original"])).suffix.lower()
            for row in records
            if row.get("evi_path_original")
        )
        print(f"  optional table sources: {format_counts(source_suffixes) or 'none'}")

    operations = counts(records, "operation")
    operations.pop("<missing>", None)
    if operations:
        print(f"  operations: {format_counts(operations)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-root", type=Path, default=Path("sciclaimeval-data/data"))
    parser.add_argument("--test-root", type=Path, default=Path("sciclaimeval-test-data/data"))
    args = parser.parse_args()

    releases = (
        ("dev", 1, args.dev_root / "dev_task1_release.json"),
        ("dev", 2, args.dev_root / "dev_task2_release.json"),
        ("test", 1, args.test_root / "test_task1_release.json"),
        ("test", 2, args.test_root / "test_task2_release.json"),
    )
    missing = [path for _, _, path in releases if not path.is_file()]
    if missing:
        parser.error("Missing release file(s): " + ", ".join(str(path) for path in missing))

    for split, task, path in releases:
        print_summary(split, task, path)


if __name__ == "__main__":
    main()
