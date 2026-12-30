"""Annotate prepared examples with Relik and produce hybrid results."""

import argparse
import json
import os
import resource
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "sapienzanlp/relik-entity-linking-large"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-name", choices=["hotpotqa", "2wiki"], default="hotpotqa")
    parser.add_argument("--num-results", type=int, default=1000)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default=None)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--top-k", type=int, nargs="+", default=[2, 5])
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=1,
        help="Atomically save annotations after this many newly completed examples.",
    )
    parser.add_argument(
        "--timing-out",
        type=Path,
        help="Timing sidecar path (defaults to <annotation-output-stem>_timing.json).",
    )
    parser.add_argument(
        "--inspect-cache",
        action="store_true",
        help="Audit annotation completeness and exit without modifying files.",
    )
    return parser.parse_args()


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file, object_pairs_hook=_reject_duplicate_keys)


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(value, file, indent=2, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def load_annotations(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    annotations = load_json(path)
    if not isinstance(annotations, dict):
        raise ValueError(f"Annotation cache must be a JSON object: {path}")
    return annotations


def annotation_status(example: dict[str, Any], annotation: Any) -> str:
    if not isinstance(annotation, dict):
        return "corrupt"
    if not isinstance(annotation.get("query_entities"), list):
        return "corrupt"
    document_entities = annotation.get("document_entities")
    if not isinstance(document_entities, dict):
        return "corrupt"
    expected_titles = {
        document.get("title")
        for document in example.get("documents", [])
        if isinstance(document, dict) and isinstance(document.get("title"), str)
    }
    if not expected_titles.issubset(document_entities):
        return "partial"
    return "complete"


def cache_report(
    examples: list[dict[str, Any]], annotations: dict[str, Any]
) -> dict[str, Any]:
    complete = []
    partial = []
    corrupt = []
    for example in examples:
        example_id = example["id"]
        if example_id not in annotations:
            continue
        status = annotation_status(example, annotations[example_id])
        if status == "complete":
            complete.append(example_id)
        elif status == "partial":
            partial.append(example_id)
        else:
            corrupt.append(example_id)
    remaining = [
        example["id"]
        for example in examples
        if example["id"] not in annotations
        or annotation_status(example, annotations[example["id"]]) != "complete"
    ]
    return {
        "total_dataset_ids": len(examples),
        "complete_ids": complete,
        "partial_ids": partial,
        "corrupt_ids": corrupt,
        "remaining_ids": remaining,
        "extra_cache_ids": sorted(set(annotations) - {example["id"] for example in examples}),
    }


def inspect_cache(dataset_path: Path, annotations_path: Path) -> dict[str, Any]:
    dataset = load_json(dataset_path)
    examples = dataset["examples"]
    try:
        annotations = load_annotations(annotations_path)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        report = {
            "total_dataset_ids": len(examples),
            "complete_ids": [],
            "partial_ids": [],
            "corrupt_ids": ["<cache-file>"],
            "remaining_ids": [example["id"] for example in examples],
            "extra_cache_ids": [],
            "cache_error": str(error),
        }
    else:
        report = cache_report(examples, annotations)

    print(f"Total dataset IDs: {report['total_dataset_ids']}")
    print(f"Complete cached IDs: {len(report['complete_ids'])}")
    print(f"Partial IDs: {json.dumps(report['partial_ids'])}")
    print(f"Corrupt IDs: {json.dumps(report['corrupt_ids'])}")
    print(f"Remaining IDs: {json.dumps(report['remaining_ids'])}")
    if report["extra_cache_ids"]:
        print(f"Extra cache IDs: {json.dumps(report['extra_cache_ids'])}")
    if "cache_error" in report:
        print(f"Cache error: {report['cache_error']}")
    return report


def extract_entities(model: Any, text: str) -> set[str]:
    result = model(text)
    return {span.label for span in result.spans}


def runtime_details(requested_device: str | None) -> tuple[str, str | None, Any]:
    import torch

    cuda_active = (
        requested_device.lower().startswith("cuda")
        if requested_device
        else torch.cuda.is_available()
    )
    cuda_active = cuda_active and torch.cuda.is_available()
    device = "cuda" if cuda_active else "cpu"
    gpu_name = torch.cuda.get_device_name() if cuda_active else None
    return device, gpu_name, torch


def process_rss_bytes() -> int:
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak_rss if os.uname().sysname == "Darwin" else peak_rss * 1024)


def append_timing_record(path: Path, record: dict[str, Any]) -> None:
    if path.exists():
        data = load_json(path)
        if not isinstance(data, dict) or not isinstance(data.get("runs"), list):
            raise ValueError(f"Timing sidecar must contain a 'runs' list: {path}")
    else:
        data = {"runs": []}
    data["runs"].append(record)
    write_json_atomic(path, data)


def annotate_examples(
    examples: list[dict[str, Any]],
    annotations: dict[str, Any],
    model: Any,
    annotations_path: Path,
    timing_path: Path,
    checkpoint_interval: int,
    requested_device: str | None,
    run_started_at: float | None = None,
) -> None:
    if checkpoint_interval < 1:
        raise ValueError("--checkpoint-interval must be positive")

    device, gpu_name, torch = runtime_details(requested_device)
    cuda_active = device == "cuda"
    if cuda_active:
        torch.cuda.reset_peak_memory_stats()

    pending = [
        example
        for example in examples
        if annotation_status(example, annotations.get(example["id"])) != "complete"
    ]
    if pending and model is None:
        raise ValueError("A model is required when uncached examples remain")

    started = run_started_at if run_started_at is not None else time.perf_counter()
    query_seconds = []
    processed = 0
    documents_linked = 0
    try:
        for example in pending:
            query_started = time.perf_counter()
            query_entities = sorted(extract_entities(model, example["question"]))
            document_entities = {
                document["title"]: sorted(
                    extract_entities(model, document["text"])
                )
                for document in example["documents"]
            }
            query_seconds.append(time.perf_counter() - query_started)
            annotations[example["id"]] = {
                "question": example["question"],
                "query_entities": query_entities,
                "document_entities": document_entities,
            }
            processed += 1
            documents_linked += len(example["documents"])
            if processed % checkpoint_interval == 0:
                write_json_atomic(annotations_path, annotations)
                print(f"[{processed}/{len(pending)}] {example['id']}")
        if processed % checkpoint_interval:
            write_json_atomic(annotations_path, annotations)
    finally:
        wall_seconds = time.perf_counter() - started
        record = {
            "device": device,
            "gpu_name": gpu_name,
            "checkpoint_interval": checkpoint_interval,
            "queries_processed": processed,
            "total_documents_linked": documents_linked,
            "wall_clock_seconds": wall_seconds,
            "mean_seconds_per_query": (
                statistics.mean(query_seconds) if query_seconds else 0.0
            ),
            "median_seconds_per_query": (
                statistics.median(query_seconds) if query_seconds else 0.0
            ),
            "mean_seconds_per_document": (
                wall_seconds / documents_linked if documents_linked else 0.0
            ),
        }
        if cuda_active:
            record["peak_cuda_memory_bytes"] = int(
                torch.cuda.max_memory_allocated()
            )
        else:
            record["peak_process_rss_bytes"] = process_rss_bytes()
        append_timing_record(timing_path, record)


def recall_at_k(ranking: list[str], gold_titles: set[str], k: int) -> float:
    return len(set(ranking[:k]) & gold_titles) / len(gold_titles) if gold_titles else 0.0


def main() -> None:
    args = parse_args()
    if args.num_results < 1:
        raise ValueError("--num-results must be positive")
    if args.checkpoint_interval < 1:
        raise ValueError("--checkpoint-interval must be positive")
    if args.dataset is None:
        split = "validation" if args.dataset_name == "hotpotqa" else "dev"
        args.dataset = Path(f"data/{args.dataset_name}_{split}_{args.num_results}.json")
    if args.annotations is None:
        args.annotations = Path(
            f"data/{args.dataset_name}_relik_annotations_{args.num_results}.json"
        )
    if args.timing_out is None:
        args.timing_out = args.annotations.with_name(
            f"{args.annotations.stem}_timing.json"
        )
    if args.inspect_cache:
        inspect_cache(args.dataset, args.annotations)
        return
    if args.embeddings is None:
        args.embeddings = Path(
            f"data/{args.dataset_name}_embeddings_{args.num_results}.json"
        )
    if args.output is None:
        args.output = Path(
            f"results/{args.dataset_name}_retrieval_{args.num_results}.json"
        )

    prepared = load_json(args.dataset)
    embedding_file = load_json(args.embeddings)
    embeddings = embedding_file["results"]
    annotations = load_annotations(args.annotations)
    pending = [
        example
        for example in prepared["examples"]
        if annotation_status(example, annotations.get(example["id"])) != "complete"
    ]
    print(
        f"Annotating {len(pending)} examples "
        f"({len(prepared['examples']) - len(pending)} complete in cache)."
    )
    run_started_at = time.perf_counter()
    relik = None
    if pending:
        from relik import Relik

        model_kwargs = {}
        if args.device:
            model_kwargs["device"] = args.device
        relik = Relik.from_pretrained(args.model, **model_kwargs)
    annotate_examples(
        prepared["examples"],
        annotations,
        relik,
        args.annotations,
        args.timing_out,
        args.checkpoint_interval,
        args.device,
        run_started_at,
    )

    results = []
    recalls = {k: [] for k in args.top_k}
    for example in prepared["examples"]:
        example_id = example["id"]
        semantic = embeddings[example_id]
        annotation = annotations[example_id]
        query_entities = set(annotation["query_entities"])
        hybrid_details = []
        document_entities = annotation["document_entities"]
        for title, semantic_score in semantic["semantic_scores"].items():
            matched = query_entities & set(document_entities.get(title, []))
            hybrid_details.append(
                {
                    "title": title,
                    "semantic_score": semantic_score,
                    "entity_match": int(bool(matched)),
                    "matched_entities": sorted(matched),
                    "hybrid_score": semantic_score + args.alpha * bool(matched),
                }
            )
        hybrid_details.sort(key=lambda item: item["hybrid_score"], reverse=True)
        hybrid_ranking = [item["title"] for item in hybrid_details]
        metrics = {"bge": {}, "hybrid": {}}
        gold_titles = set(example["gold_titles"])
        for k in args.top_k:
            bge = recall_at_k(semantic["semantic_ranking"], gold_titles, k)
            hybrid = recall_at_k(hybrid_ranking, gold_titles, k)
            recalls[k].append((bge, hybrid))
            metrics["bge"][f"recall@{k}"] = bge
            metrics["hybrid"][f"recall@{k}"] = hybrid
        results.append(
            {
                "id": example_id,
                "question": example["question"],
                "gold_titles": sorted(gold_titles),
                "query_entities": sorted(query_entities),
                "metrics": metrics,
                "semantic_ranking": semantic["semantic_ranking"],
                "hybrid_ranking": hybrid_ranking,
                "semantic_scores": semantic["semantic_scores"],
                "hybrid_details": hybrid_details,
            }
        )

    summary = {}
    comparison = {}
    for k, values in recalls.items():
        bge_values = [value[0] for value in values]
        hybrid_values = [value[1] for value in values]
        mean_bge = sum(bge_values) / len(values) if values else 0.0
        mean_hybrid = sum(hybrid_values) / len(values) if values else 0.0
        summary[f"recall@{k}"] = {
            "bge": mean_bge,
            "hybrid": mean_hybrid,
            "delta": mean_hybrid - mean_bge,
        }
        comparison[f"recall@{k}"] = {
            "hybrid_wins": sum(h > b for b, h in values),
            "hybrid_losses": sum(h < b for b, h in values),
            "ties": sum(h == b for b, h in values),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "configuration": {
                    "num_examples": len(results),
                    "embedding_model": embedding_file.get("embedding_model"),
                    "relik_model": args.model,
                    "alpha": args.alpha,
                    "top_k_values": args.top_k,
                },
                "summary": summary,
                "comparison": comparison,
                "results": results,
            },
            file,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved annotations to {args.annotations}")
    print(f"Saved hybrid results to {args.output}")


if __name__ == "__main__":
    main()
