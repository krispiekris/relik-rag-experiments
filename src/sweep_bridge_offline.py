"""Offline CPU sweep for 2-hop entity-bridge and title-aware reranking."""

import argparse
import json
import subprocess
from pathlib import Path


DEFAULT_BETAS = [0.0, 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50]


def get_git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def norm(text: str) -> str:
    return " ".join(text.casefold().split())


def recall_at_k(ranking: list[str], gold_titles: set[str], k: int) -> float:
    return len(set(ranking[:k]) & gold_titles) / len(gold_titles) if gold_titles else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline 2-hop bridge reranking sweep.")
    parser.add_argument("--dataset-name", choices=["hotpotqa", "2wiki"], default="2wiki")
    parser.add_argument("--cache-size", type=int, default=1000)
    parser.add_argument(
        "--retrieval-json",
        type=Path,
        default=None,
        help="Legacy evaluate_retrieval.py output JSON (e.g., results/retrieval_1000.json).",
    )
    parser.add_argument(
        "--relik-cache",
        type=Path,
        default=None,
        help="Legacy Relik annotations JSON (e.g., data/relik_annotations_1000.json).",
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--num-examples", type=int, default=500)
    parser.add_argument(
        "--mode",
        choices=["bridge_2hop", "title_1hop", "combined"],
        default="bridge_2hop",
        help="Signal to boost candidate doc titles.",
    )
    parser.add_argument(
        "--seed-k",
        type=int,
        default=1,
        help="Number of top BGE docs used as 1st-hop seeds for bridge_2hop.",
    )
    parser.add_argument("--betas", type=float, nargs="+", default=DEFAULT_BETAS)
    parser.add_argument("--top-k", type=int, nargs="+", default=[2, 5])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.retrieval_json is not None and args.relik_cache is None:
        parser.error("--relik-cache is required when --retrieval-json is provided.")
    return args


def main() -> None:
    args = parse_args()
    split = "validation" if args.dataset_name == "hotpotqa" else "dev"

    if args.retrieval_json is not None:
        with args.retrieval_json.open(encoding="utf-8") as f:
            legacy_results = json.load(f)["results"]
        with args.relik_cache.open(encoding="utf-8") as f:
            annotations = json.load(f)
        examples_by_id = {r["id"]: r for r in legacy_results}
        emb_results = {r["id"]: r for r in legacy_results}
        all_ids = [r["id"] for r in legacy_results]
    else:
        with Path(f"data/{args.dataset_name}_{split}_{args.cache_size}.json").open(
            encoding="utf-8"
        ) as f:
            dataset_raw = json.load(f)
        with Path(f"data/{args.dataset_name}_embeddings_{args.cache_size}.json").open(
            encoding="utf-8"
        ) as f:
            emb_results = json.load(f)["results"]
        with Path(f"data/{args.dataset_name}_relik_annotations_{args.cache_size}.json").open(
            encoding="utf-8"
        ) as f:
            annotations = json.load(f)
        examples_by_id = {ex["id"]: ex for ex in dataset_raw["examples"]}
        all_ids = [ex["id"] for ex in dataset_raw["examples"]]

    if args.manifest is not None:
        with args.manifest.open(encoding="utf-8") as f:
            manifest = json.load(f)
        target_ids = manifest["ids"]
        subset_label = manifest.get("manifest_name", args.manifest.stem)
    else:
        target_ids = all_ids[: args.num_examples]
        subset_label = f"{split}{len(target_ids)}"

    if args.output is None:
        args.output = Path(
            f"results/{args.dataset_name}_{args.mode}_seed{args.seed_k}_{subset_label}.json"
        )

    metrics = {
        beta: {k: {"recall_sum": 0.0, "wins": 0, "losses": 0, "ties": 0} for k in args.top_k}
        for beta in args.betas
    }
    bge_sums = {k: 0.0 for k in args.top_k}

    for qid in target_ids:
        ex = examples_by_id[qid]
        emb = emb_results[qid]
        ann = annotations[qid]

        gold_titles = set(ex["gold_titles"])
        sem_scores: dict[str, float] = emb["semantic_scores"]
        sem_ranking: list[str] = emb["semantic_ranking"]
        doc_ents_raw: dict[str, list[str]] = ann["document_entities"]

        query_ents = {norm(e) for e in ann["query_entities"]}
        seed_titles = sem_ranking[: args.seed_k]
        seed_set = set(seed_titles)
        bridge_ents = {
            norm(e) for t in seed_titles for e in doc_ents_raw.get(t, [])
        }

        bge_recalls = {k: recall_at_k(sem_ranking, gold_titles, k) for k in args.top_k}
        for k, r in bge_recalls.items():
            bge_sums[k] += r

        doc_signals = []
        for rank_idx, title in enumerate(sem_ranking):
            t_norm = norm(title)
            is_bridge = int((title not in seed_set) and (t_norm in bridge_ents))
            is_title_1hop = int(t_norm in query_ents)

            if args.mode == "bridge_2hop":
                signal = is_bridge
            elif args.mode == "title_1hop":
                signal = is_title_1hop
            else:
                signal = int(bool(is_bridge or is_title_1hop))

            doc_signals.append((title, float(sem_scores[title]), signal, rank_idx))

        for beta in args.betas:
            ranked = sorted(
                doc_signals, key=lambda x: (-(x[1] + beta * x[2]), x[3])
            )
            hyb_ranking = [x[0] for x in ranked]

            for k in args.top_k:
                hyb_r = recall_at_k(hyb_ranking, gold_titles, k)
                bge_r = bge_recalls[k]
                entry = metrics[beta][k]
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
        f"Dataset: {args.dataset_name} | Subset: {subset_label} ({n}) "
        f"| Mode: {args.mode} (seed_k={args.seed_k})"
    )
    header = "beta    | " + " | ".join(f"R@{k} (Delta)   W/L/T" for k in args.top_k)
    print(header)
    print("-" * len(header))

    rows = []
    for beta in args.betas:
        row = {"beta": beta}
        cols = []
        for k in args.top_k:
            e = metrics[beta][k]
            mean_r = e["recall_sum"] / n
            delta = mean_r - bge_baseline[f"recall@{k}"]
            row[f"recall@{k}"] = mean_r
            row[f"delta@{k}"] = delta
            row[f"wins@{k}"] = e["wins"]
            row[f"losses@{k}"] = e["losses"]
            row[f"ties@{k}"] = e["ties"]
            cols.append(f"{mean_r:.4f} ({delta:+.4f}) {e['wins']}/{e['losses']}/{e['ties']}")
        print(f"{beta:<7.3f} | " + " | ".join(cols))
        rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "configuration": {
                    "dataset_name": args.dataset_name,
                    "subset_label": subset_label,
                    "mode": args.mode,
                    "seed_k": args.seed_k,
                    "num_examples": n,
                    "git_commit": get_git_commit(),
                },
                "bge_baseline": bge_baseline,
                "results": rows,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()