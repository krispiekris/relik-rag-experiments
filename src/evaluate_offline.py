"""Offline CPU evaluation of BGE vs. ReLiK hybrid retrieval."""

import argparse
import json
import subprocess
from pathlib import Path


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def calculate_recall(retrieved_titles: list[str], gold_titles: set[str], k: int) -> float:
    if not gold_titles:
        return 0.0
    retrieved_at_k = set(retrieved_titles[:k])
    return len(retrieved_at_k & gold_titles) / len(gold_titles)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline evaluation of BGE vs. ReLiK hybrid retrieval."
    )
    parser.add_argument(
        "--dataset-name",
        choices=["hotpotqa", "2wiki"],
        default="2wiki",
        help="Dataset to evaluate (used to infer default file paths).",
    )
    parser.add_argument(
        "--cache-size",
        type=int,
        default=1000,
        help="Size suffix of the prepared dataset and cache files (default: 1000).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional manifest JSON containing exact question IDs to evaluate (overrides --num-examples).",
    )
    parser.add_argument(
        "--num-examples",
        type=int,
        default=500,
        help="Number of leading examples to evaluate if --manifest is not provided.",
    )
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--embeddings", type=Path, default=None)
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--alpha", type=float, default=0.10)
    parser.add_argument("--top-k", type=int, nargs="+", default=[2, 5])
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    split = "validation" if args.dataset_name == "hotpotqa" else "dev"
    if args.dataset is None:
        args.dataset = Path(f"data/{args.dataset_name}_{split}_{args.cache_size}.json")
    if args.embeddings is None:
        args.embeddings = Path(f"data/{args.dataset_name}_embeddings_{args.cache_size}.json")
    if args.annotations is None:
        args.annotations = Path(f"data/{args.dataset_name}_relik_annotations_{args.cache_size}.json")

    with args.dataset.open("r", encoding="utf-8") as f:
        dataset_raw = json.load(f)
    with args.embeddings.open("r", encoding="utf-8") as f:
        embeddings_raw = json.load(f)
    with args.annotations.open("r", encoding="utf-8") as f:
        annotations = json.load(f)

    examples_by_id = {ex["id"]: ex for ex in dataset_raw["examples"]}
    emb_results = embeddings_raw["results"]

    if args.manifest is not None:
        with args.manifest.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        target_ids: list[str] = manifest["ids"]
        subset_label = manifest.get("manifest_name", args.manifest.stem)
        selection_mode = f"manifest:{args.manifest}"
    else:
        if args.num_examples < 1 or args.num_examples > len(dataset_raw["examples"]):
            raise ValueError(
                f"--num-examples must be between 1 and {len(dataset_raw['examples'])}"
            )
        target_ids = [ex["id"] for ex in dataset_raw["examples"][: args.num_examples]]
        subset_label = f"{split}{len(target_ids)}"
        selection_mode = f"first_{len(target_ids)}_prepared_order"

    if args.output is None:
        args.output = Path(
            f"results/{args.dataset_name}_retrieval_{subset_label}_alpha_{args.alpha:.2f}.json"
        )

    # Strict coverage check across all sources
    missing_dataset = [qid for qid in target_ids if qid not in examples_by_id]
    missing_emb = [qid for qid in target_ids if qid not in emb_results]
    missing_ann = [qid for qid in target_ids if qid not in annotations]

    if missing_dataset or missing_emb or missing_ann:
        raise ValueError(
            f"Missing target IDs -> dataset: {len(missing_dataset)}, "
            f"embeddings: {len(missing_emb)}, annotations: {len(missing_ann)}"
        )

    bge_recalls = {k: [] for k in args.top_k}
    hybrid_recalls = {k: [] for k in args.top_k}
    all_results = []

    for qid in target_ids:
        ex = examples_by_id[qid]
        emb = emb_results[qid]
        ann = annotations[qid]

        question = ex["question"]
        gold_titles = set(ex["gold_titles"])
        semantic_scores: dict[str, float] = emb["semantic_scores"]
        semantic_ranking: list[str] = emb["semantic_ranking"]

        query_entities = set(ann["query_entities"])
        doc_entities_map = {
            title: set(ents) for title, ents in ann["document_entities"].items()
        }

        hybrid_documents = []
        for rank_idx, title in enumerate(semantic_ranking):
            sem_score = float(semantic_scores[title])
            matched_entities = query_entities & doc_entities_map.get(title, set())
            entity_match = int(bool(matched_entities))
            hybrid_score = sem_score + args.alpha * entity_match

            hybrid_documents.append(
                {
                    "title": title,
                    "semantic_score": sem_score,
                    "entity_match": entity_match,
                    "matched_entities": sorted(matched_entities),
                    "hybrid_score": hybrid_score,
                    "_semantic_rank": rank_idx,
                }
            )

        # Sort by hybrid_score desc; break ties using original semantic_ranking order
        hybrid_documents.sort(key=lambda item: (-item["hybrid_score"], item["_semantic_rank"]))
        for item in hybrid_documents:
            del item["_semantic_rank"]

        hybrid_ranking = [item["title"] for item in hybrid_documents]

        example_metrics = {"bge": {}, "hybrid": {}}
        for k in args.top_k:
            bge_r = calculate_recall(semantic_ranking, gold_titles, k)
            hyb_r = calculate_recall(hybrid_ranking, gold_titles, k)
            bge_recalls[k].append(bge_r)
            hybrid_recalls[k].append(hyb_r)
            example_metrics["bge"][f"recall@{k}"] = bge_r
            example_metrics["hybrid"][f"recall@{k}"] = hyb_r

        all_results.append(
            {
                "id": qid,
                "question": question,
                "gold_titles": sorted(gold_titles),
                "query_entities": sorted(query_entities),
                "metrics": example_metrics,
                "semantic_ranking": semantic_ranking,
                "hybrid_ranking": hybrid_ranking,
                "semantic_scores": semantic_scores,
                "hybrid_details": hybrid_documents,
            }
        )

    summary = {}
    comparison = {}
    for k in args.top_k:
        mean_bge = sum(bge_recalls[k]) / len(bge_recalls[k])
        mean_hyb = sum(hybrid_recalls[k]) / len(hybrid_recalls[k])
        summary[f"recall@{k}"] = {
            "bge": mean_bge,
            "hybrid": mean_hyb,
            "delta": mean_hyb - mean_bge,
        }
        comparison[f"recall@{k}"] = {
            "hybrid_wins": sum(h > b for b, h in zip(bge_recalls[k], hybrid_recalls[k])),
            "hybrid_losses": sum(h < b for b, h in zip(bge_recalls[k], hybrid_recalls[k])),
            "ties": sum(h == b for b, h in zip(bge_recalls[k], hybrid_recalls[k])),
        }

    output_payload = {
        "configuration": {
            "dataset_name": args.dataset_name,
            "selection_mode": selection_mode,
            "subset_label": subset_label,
            "dataset": str(args.dataset),
            "embeddings_cache": str(args.embeddings),
            "annotations_cache": str(args.annotations),
            "embedding_model": embeddings_raw.get("embedding_model", "BAAI/bge-base-en-v1.5"),
            "relik_model": "sapienzanlp/relik-entity-linking-large",
            "num_examples": len(target_ids),
            "annotation_cache_size": len(annotations),
            "alpha": args.alpha,
            "top_k_values": args.top_k,
            "git_commit": get_git_commit(),
        },
        "summary": summary,
        "comparison": comparison,
        "results": all_results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(
        f"Dataset: {args.dataset_name} | Subset: {subset_label} "
        f"({len(target_ids)} examples, cache={len(annotations)}) | alpha={args.alpha}"
    )
    for k in args.top_k:
        s = summary[f"recall@{k}"]
        c = comparison[f"recall@{k}"]
        print(
            f"Recall@{k}: BGE={s['bge']:.4f} | Hybrid={s['hybrid']:.4f} "
            f"(Delta={s['delta']:+.4f}) | W/L/T={c['hybrid_wins']}/{c['hybrid_losses']}/{c['ties']}"
        )
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()