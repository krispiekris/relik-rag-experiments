"""Export answer sidecars aligned to the prepared benchmark examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

if __package__:
    from .prepare_dataset import DATASETS
else:
    from prepare_dataset import DATASETS


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export raw benchmark answers for a prepared dataset."
    )
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="hotpotqa")
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _raw_id(row: dict[str, Any], dataset: str) -> str:
    field = "id" if dataset == "hotpotqa" else "_id"
    return str(row[field])


def export_answers(
    dataset_name: str, dataset_path: Path, output_path: Path
) -> dict[str, str | list[str]]:
    from datasets import load_dataset

    prepared = json.loads(dataset_path.read_text(encoding="utf-8"))
    examples = prepared.get("examples")
    if not isinstance(examples, list):
        raise ValueError(f"Prepared dataset must contain an examples list: {dataset_path}")

    metadata = DATASETS[dataset_name]
    raw = load_dataset(metadata["path"], metadata["config"], split=metadata["split"])
    if dataset_name == "2wiki":
        raw = raw.shuffle(seed=42)
    raw_by_id: dict[str, dict[str, Any]] = {}
    for row in raw:
        query_id = _raw_id(row, dataset_name)
        if query_id in raw_by_id:
            raise ValueError(f"Duplicate raw dataset ID: {query_id}")
        raw_by_id[query_id] = row

    answers: dict[str, str | list[str]] = {}
    missing = []
    for example in examples:
        query_id = str(example["id"])
        source = raw_by_id.get(query_id)
        if source is None:
            missing.append(query_id)
            continue
        answer = source.get("answer")
        if not isinstance(answer, str) and not (
            isinstance(answer, list)
            and answer
            and all(isinstance(alias, str) for alias in answer)
        ):
            raise ValueError(f"Raw dataset has no valid answer for {query_id}.")
        answers[query_id] = answer
    if missing:
        raise ValueError(
            f"Answer export alignment failed: {len(missing)}/{len(examples)} "
            f"prepared IDs are missing (first: {missing[0]})."
        )
    if len(answers) != len(examples):
        raise AssertionError("Answer sidecar does not cover every prepared ID.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(answers, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Exported {len(answers)}/{len(examples)} aligned answers to {output_path}")
    return answers


def main() -> None:
    args = parse_args()
    if args.dataset_path is None:
        args.dataset_path = ROOT / (
            f"data/{args.dataset}_{'validation' if args.dataset == 'hotpotqa' else 'dev'}_1000.json"
        )
    if args.output is None:
        prepared = json.loads(args.dataset_path.read_text(encoding="utf-8"))
        args.output = ROOT / f"data/{args.dataset}_answers_{len(prepared['examples'])}.json"
    export_answers(args.dataset, args.dataset_path, args.output)


if __name__ == "__main__":
    main()
