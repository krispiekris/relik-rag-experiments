"""Offline diagnostic of ReLiK question-document entity coverage and bridge signals."""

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


def normalize(entity: str, casefold: bool) -> str:
    cleaned = " ".join(entity.split())
    return cleaned.casefold() if casefold else cleaned


def pct(value: int, total: int) -> float:
    return (100.0 * value / total) if total else 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze ReLiK entity coverage on a prepared dataset or manifest."
    )
    parser.add_argument("--dataset-name", choices=["hotpotqa", "2wiki"], default="2wiki")
    parser.add_argument("--cache-size", type=int, default=1000)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--num-examples", type=int, default=500)
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--annotations", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--casefold",
        action="store_true",
        help="Casefold entity labels before matching (default: exact match, matching evaluate_offline.py).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    split = "validation" if args.dataset_name == "hotpotqa" else "dev"
    if args.dataset is None:
        args.dataset = Path(f"data/{args.dataset_name}_{split}_{args.cache_size}.json")
    if args.annotations is None:
        args.annotations = Path(
            f"data/{args.dataset_name}_relik_annotations_{args.cache_size}.json"
        )

    with args.dataset.open("r", encoding="utf-8") as f:
        dataset_raw = json.load(f)
    with args.annotations.open("r", encoding="utf-8") as f:
        annotations = json.load(f)

    examples_by_id = {ex["id"]: ex for ex in dataset_raw["examples"]}

    if args.manifest is not None:
        with args.manifest.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        target_ids: list[str] = manifest["ids"]
        subset_label = manifest.get("manifest_name", args.manifest.stem)
    else:
        target_ids = [ex["id"] for ex in dataset_raw["examples"][: args.num_examples]]
        subset_label = f"{split}{len(target_ids)}"

    if args.output is None:
        args.output = Path(f"results/{args.dataset_name}_entity_coverage_{subset_label}.json")

    missing_dataset = [qid for qid in target_ids if qid not in examples_by_id]
    missing_ann = [qid for qid in target_ids if qid not in annotations]
    if missing_dataset or missing_ann:
        raise ValueError(
            f"Missing target IDs -> dataset: {len(missing_dataset)}, annotations: {len(missing_ann)}"
        )

    q_any = q_gold = q_dist = 0
    q_gold_only = q_dist_only = q_both = q_none = 0
    q_all_gold_covered = q_one_gold_covered = q_zero_gold_covered = 0

    query_ents_total = query_ents_any = query_ents_gold = query_ents_dist = 0
    gold_docs_total = gold_docs_overlap = 0
    dist_docs_total = dist_docs_overlap = 0

    # Extra diagnostics for Step 5
    uncovered_gold_docs_matching_query_title = 0
    uncovered_gold_docs_bridged_by_other_gold_entities = 0
    missing_doc_annotations = 0

    for qid in target_ids:
        ex = examples_by_id[qid]
        ann = annotations[qid]

        gold_titles = set(ex["gold_titles"])
        doc_titles = [doc["title"] for doc in ex["documents"]]
        doc_entities_raw = ann.get("document_entities", {})

        query_ents = {normalize(e, args.casefold) for e in ann.get("query_entities", [])}
        query_ents_ci = {normalize(e, True) for e in ann.get("query_entities", [])}
        query_ents_total += len(query_ents)

        all_doc_ents: set[str] = set()
        gold_doc_ents: set[str] = set()
        dist_doc_ents: set[str] = set()
        per_gold_ents_ci: dict[str, set[str]] = {}

        gold_covered_titles: set[str] = set()

        for title in doc_titles:
            if title not in doc_entities_raw:
                missing_doc_annotations += 1
                ents = set()
                ents_ci = set()
            else:
                ents = {normalize(e, args.casefold) for e in doc_entities_raw[title]}
                ents_ci = {normalize(e, True) for e in doc_entities_raw[title]}

            all_doc_ents.update(ents)
            has_overlap = bool(query_ents & ents)

            if title in gold_titles:
                gold_docs_total += 1
                gold_doc_ents.update(ents)
                per_gold_ents_ci[title] = ents_ci
                if has_overlap:
                    gold_docs_overlap += 1
                    gold_covered_titles.add(title)
            else:
                dist_docs_total += 1
                dist_doc_ents.update(ents)
                if has_overlap:
                    dist_docs_overlap += 1

        # Diagnostics on uncovered gold documents
        for title in gold_titles - gold_covered_titles:
            title_ci = normalize(title, True)
            if title_ci in query_ents_ci:
                uncovered_gold_docs_matching_query_title += 1
            other_gold_ents_ci = set().union(
                *(ents for t, ents in per_gold_ents_ci.items() if t != title)
            )
            if title_ci in other_gold_ents_ci:
                uncovered_gold_docs_bridged_by_other_gold_entities += 1

        shared_any = query_ents & all_doc_ents
        shared_gold = query_ents & gold_doc_ents
        shared_dist = query_ents & dist_doc_ents

        if shared_any:
            q_any += 1
        if shared_gold:
            q_gold += 1
        if shared_dist:
            q_dist += 1

        if shared_gold and not shared_dist:
            q_gold_only += 1
        elif shared_dist and not shared_gold:
            q_dist_only += 1
        elif shared_gold and shared_dist:
            q_both += 1
        else:
            q_none += 1

        query_ents_any += len(shared_any)
        query_ents_gold += len(shared_gold)
        query_ents_dist += len(shared_dist)

        if len(gold_covered_titles) == len(gold_titles):
            q_all_gold_covered += 1
        elif len(gold_covered_titles) == 1:
            q_one_gold_covered += 1
        elif len(gold_covered_titles) == 0:
            q_zero_gold_covered += 1

    n = len(target_ids)
    uncovered_gold_total = gold_docs_total - gold_docs_overlap

    report = {
        "configuration": {
            "dataset_name": args.dataset_name,
            "subset_label": subset_label,
            "num_examples": n,
            "casefold": args.casefold,
            "git_commit": get_git_commit(),
        },
        "question_level": {
            "any_overlap": q_any,
            "gold_overlap": q_gold,
            "distractor_overlap": q_dist,
            "gold_only": q_gold_only,
            "distractor_only": q_dist_only,
            "both": q_both,
            "none": q_none,
        },
        "query_entity_level": {
            "total": query_ents_total,
            "found_anywhere": query_ents_any,
            "found_in_gold": query_ents_gold,
            "found_in_distractors": query_ents_dist,
        },
        "document_level": {
            "gold_total": gold_docs_total,
            "gold_with_query_overlap": gold_docs_overlap,
            "distractor_total": dist_docs_total,
            "distractor_with_query_overlap": dist_docs_overlap,
        },
        "gold_coverage_per_question": {
            "all_gold_covered": q_all_gold_covered,
            "exactly_one_gold_covered": q_one_gold_covered,
            "zero_gold_covered": q_zero_gold_covered,
        },
        "uncovered_gold_diagnostics": {
            "uncovered_gold_docs_total": uncovered_gold_total,
            "matched_by_query_entity_via_title": uncovered_gold_docs_matching_query_title,
            "bridged_by_other_gold_doc_entities": uncovered_gold_docs_bridged_by_other_gold_entities,
        },
        "missing_document_annotations": missing_doc_annotations,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"RELIK ENTITY COVERAGE — {args.dataset_name} ({subset_label}, n={n}, casefold={args.casefold})")
    print("=" * 72)
    print(f"Question overlap: Any={q_any}/{n} ({pct(q_any, n):.1f}%) | Gold={q_gold}/{n} ({pct(q_gold, n):.1f}%) | Distractor={q_dist}/{n} ({pct(q_dist, n):.1f}%)")
    print(f"Overlap split:    Gold-only={q_gold_only} | Distractor-only={q_dist_only} | Both={q_both} | None={q_none}")
    print(f"Query entities:   Any={query_ents_any}/{query_ents_total} ({pct(query_ents_any, query_ents_total):.1f}%) | Gold={query_ents_gold}/{query_ents_total} ({pct(query_ents_gold, query_ents_total):.1f}%) | Distractor={query_ents_dist}/{query_ents_total} ({pct(query_ents_dist, query_ents_total):.1f}%)")
    print(f"Doc-level match:  Gold={gold_docs_overlap}/{gold_docs_total} ({pct(gold_docs_overlap, gold_docs_total):.1f}%) | Distractor={dist_docs_overlap}/{dist_docs_total} ({pct(dist_docs_overlap, dist_docs_total):.1f}%)")
    print(f"Gold docs/q:      All={q_all_gold_covered} | One={q_one_gold_covered} | Zero={q_zero_gold_covered}")
    print(f"Uncovered gold ({uncovered_gold_total} docs):")
    print(f"  - Title matches a query entity:           {uncovered_gold_docs_matching_query_title} ({pct(uncovered_gold_docs_matching_query_title, uncovered_gold_total):.1f}%)")
    print(f"  - Title appears in another gold doc ents: {uncovered_gold_docs_bridged_by_other_gold_entities} ({pct(uncovered_gold_docs_bridged_by_other_gold_entities, uncovered_gold_total):.1f}%)")
    print(f"Missing doc annotations: {missing_doc_annotations}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()