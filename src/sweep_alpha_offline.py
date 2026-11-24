"""Offline CPU alpha-sensitivity sweep for BGE vs. ReLiK hybrid retrieval."""

import argparse
import json
import subprocess
from pathlib import Path


DEFAULT_ALPHAS = [0.0, 0.01, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.25, 0.50, 1.00]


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
    return len(set(retrieved_titles[:k]) & gold_titles) / len(gold_titles)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline alpha-sensitivity sweep.")
    parser.add_argument("--dataset-name", choices=["hotpotqa", "2wiki"], default="2wiki")
    parser.add_argument("--cache-size", type=int, default=1000)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--num-examples", type=int, default=500)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--embeddings", type=Path, default=None)
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--alphas", type=float, nargs="+", default=DEFAULT_ALPHAS)
    parser.add_argument("--top-k", type=int, nargs="+", default=[2, 5])
    parser.add_argument(
        "--scoring-mode",
        choices=["binary", "count"],
        default="binary",
        help="Entity signal: 'binary' (0/1 match) or 'count' (number of overlapping entities).",
    )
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
        target_ids = [ex["id"] for ex in dataset_raw["examples"][: args.num_examples]]
        subset_label = f"{split}{len(target_ids)}"
        selection_mode = f"first_{len(target_ids)}_prepared_order"

    if args.output is None:
        args.output = Path(
            f"results/{args.dataset_name}_alpha_sweep_{subset_label}_{args.scoring_mode}.json"
        )

    missing_dataset = [qid for qid in target_ids if qid not in examples_by_id]
    missing_emb = [qid for qid in target_ids if qid not in emb_results]
    missing_ann = [qid for qid in target_ids if qid not in annotations]
    if missing_dataset or missing_emb or missing_ann:
        raise ValueError(
            f"Missing target IDs -> dataset: {len(missing_dataset)}, "
            f"embeddings: {len(missing_emb)}, annotations: {len(missing_ann)}"
        )

    metrics = {
        alpha: {
            k: {"recall_sum": 0.0, "wins": 0, "losses": 0, "ties": 0}
            for k in args.top_k
        }
        for alpha in args.alphas
    }
    bge_sums = {k: 0.0 for k in args.top_k}

    for qid in target_ids:
        ex = examples_by_id[qid]
        emb = emb_results[qid]
        ann = annotations[qid]

        gold_titles = set(ex["gold_titles"])
        semantic_scores: dict[str, float] = emb["semantic_scores"]
        semantic_ranking: list[str] = emb["semantic_ranking"]

        query_entities = set(ann["query_entities"])
        doc_entities_map = {
            title: set(ents) for title, ents in ann["document_entities"].items()
        }

        bge_recalls = {
            k: calculate_recall(semantic_ranking, gold_titles, k) for k in args.top_k
        }
        for k, r in bge_recalls.items():
            bge_sums[k] += r

        doc_signals = []
        for rank_idx, title in enumerate(semantic_ranking):
            sem_score = float(semantic_scores[title])
            overlap = len(query_entities & doc_entities_map.get(title, set()))
            signal = int(bool(overlap)) if args.scoring_mode == "binary" else overlap
            doc_signals.append((title, sem_score, signal, rank_idx))

        for alpha in args.alphas:
            ranked = sorted(
                doc_signals,
                key=lambda item: (-(item[1] + alpha * item[2]), item[3]),
            )
            hybrid_ranking = [item[0] for item in ranked]

            for k in args.top_k:
                hyb_r = calculate_recall(hybrid_ranking, gold_titles, k)
                bge_r = bge_recalls[k]
                entry = metrics[alpha][k]
                entry["recall_sum"] += hyb_r
                if hyb_r > bge_r:
                    entry["wins"] += 1
                elif hyb_r < bge_r:
                    entry["losses"] += 1
                else:
                    entry["ties"] += 1

    n = len(target_ids)
    bge_baseline = {f"recall@{k}": bge_sums[k] / n for k in args.top_k}

    print(
        f"Dataset: {args.dataset_name} | Subset: {subset_label} ({n} examples) "
        f"| Mode: {args.scoring_mode}"
    )
    header = "alpha   | " + " | ".join(
        f"R@{k} (Delta)   W/L/T" for k in args.top_k
    )
    print(header)
    print("-" * len(header))

    sweep_results = []
    for alpha in args.alphas:
        row = {"alpha": alpha}
        cols = []
        for k in args.top_k:
            entry = metrics[alpha][k]
            mean_r = entry["recall_sum"] / n
            delta = mean_r - bge_baseline[f"recall@{k}"]
            row[f"recall@{k}"] = mean_r
            row[f"delta@{k}"] = delta
            row[f"wins@{k}"] = entry["wins"]
            row[f"losses@{k}"] = entry["losses"]
            row[f"ties@{k}"] = entry["ties"]
            cols.append(
                f"{mean_r:.4f} ({delta:+.4f}) {entry['wins']}/{entry['losses']}/{entry['ties']}"
            )
        print(f"{alpha:<7.3f} | " + " | ".join(cols))
        sweep_results.append(row)

    payload = {
        "configuration": {
            "dataset_name": args.dataset_name,
            "selection_mode": selection_mode,
            "subset_label": subset_label,
            "scoring_mode": args.scoring_mode,
            "num_examples": n,
            "alphas": args.alphas,
            "top_k_values": args.top_k,
            "git_commit": get_git_commit(),
        },
        "bge_baseline": bge_baseline,
        "results": sweep_results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()