"""Run CPU-only offline reranking, title-matching, and masking ablations."""

import json
import random
import re
import statistics
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
HOTPOT_RETRIEVAL = ROOT / "results/retrieval_1000.json"
HOTPOT_ANNOTATIONS = ROOT / "data/relik_annotations_1000.json"
TWOWIKI_RETRIEVAL = ROOT / "results/2wiki_retrieval_dev500_alpha_0.10.json"
TWOWIKI_ANNOTATIONS = ROOT / "data/2wiki_relik_annotations_1000.json"
OUTPUT_PATH = ROOT / "results/offline_ablations.json"

BETA = 0.150
TOP_KS = (2, 5)
SEED_K_VALUES = (1, 2, 3)
MASK_FRACTIONS = (0.0, 0.25, 0.50, 0.75, 1.0)
MASK_SEEDS = (0, 1, 2, 3, 4)
TRAILING_PARENTHETICAL = re.compile(r"\s*\([^)]*\)$")


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def norm(value: Any) -> str:
    return " ".join(str(value).casefold().split())


def recall_at_k(ranking: list[str], gold_titles: set[str], k: int) -> float:
    return len(set(ranking[:k]) & gold_titles) / len(gold_titles) if gold_titles else 0.0


def title_norm(title: str, strip_parenthetical: bool) -> str:
    if strip_parenthetical:
        title = TRAILING_PARENTHETICAL.sub("", title)
    return norm(title)


def rerank(
    example: dict[str, Any],
    annotation: dict[str, Any],
    *,
    mode: str,
    seed_k: int,
    masked_indices: set[int] | None = None,
    strip_parenthetical: bool = False,
) -> list[str]:
    semantic_ranking = example["semantic_ranking"]
    if mode == "bge_only":
        return semantic_ranking

    document_entities = annotation["document_entities"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    seed_titles = semantic_ranking[:seed_k]
    seed_set = set(seed_titles)
    bridge_entities = {
        norm(entity)
        for title in seed_titles
        for entity in document_entities.get(title, [])
    }
    hidden = masked_indices or set()

    doc_signals = []
    for rank_index, title in enumerate(semantic_ranking):
        is_hidden = rank_index in hidden
        candidate_norm = (
            "" if is_hidden else title_norm(title, strip_parenthetical)
        )
        is_bridge = int(
            not is_hidden and title not in seed_set and candidate_norm in bridge_entities
        )
        is_title_1hop = int(not is_hidden and candidate_norm in query_entities)

        if mode == "title_only":
            signal = is_title_1hop
        elif mode == "bridge_only":
            signal = is_bridge
        elif mode == "combined":
            signal = int(bool(is_bridge or is_title_1hop))
        else:
            raise ValueError(f"Unknown reranking mode: {mode}")

        doc_signals.append(
            (
                title,
                float(example["semantic_scores"][title]),
                signal,
                rank_index,
            )
        )

    ranked = sorted(
        doc_signals,
        key=lambda item: (-(item[1] + BETA * item[2]), item[3]),
    )
    return [item[0] for item in ranked]


def evaluate_rankings(
    examples: list[dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
    rankings: dict[str, list[str]],
) -> dict[str, Any]:
    count = len(examples)
    totals = {
        k: {"recall_sum": 0.0, "wins": 0, "losses": 0, "ties": 0}
        for k in TOP_KS
    }
    baseline_sums = {k: 0.0 for k in TOP_KS}

    for example in examples:
        query_id = example["id"]
        gold_titles = set(example["gold_titles"])
        bge_ranking = example["semantic_ranking"]
        ranking = rankings[query_id]
        for k in TOP_KS:
            bge_recall = recall_at_k(bge_ranking, gold_titles, k)
            method_recall = recall_at_k(ranking, gold_titles, k)
            baseline_sums[k] += bge_recall
            entry = totals[k]
            entry["recall_sum"] += method_recall
            if method_recall > bge_recall:
                entry["wins"] += 1
            elif method_recall < bge_recall:
                entry["losses"] += 1
            else:
                entry["ties"] += 1

    report: dict[str, Any] = {}
    for k in TOP_KS:
        entry = totals[k]
        recall = entry["recall_sum"] / count
        baseline = baseline_sums[k] / count
        report[f"recall@{k}"] = recall
        report[f"delta@{k}"] = recall - baseline
        report[f"wins@{k}"] = entry["wins"]
        report[f"losses@{k}"] = entry["losses"]
        report[f"ties@{k}"] = entry["ties"]
    return report


def evaluate_mode(
    examples: list[dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
    *,
    mode: str,
    seed_k: int = 2,
    masked_indices_by_id: dict[str, set[int]] | None = None,
    strip_parenthetical: bool = False,
) -> dict[str, Any]:
    rankings = {
        example["id"]: rerank(
            example,
            annotations[example["id"]],
            mode=mode,
            seed_k=seed_k,
            masked_indices=(masked_indices_by_id or {}).get(example["id"]),
            strip_parenthetical=strip_parenthetical,
        )
        for example in examples
    }
    return evaluate_rankings(examples, annotations, rankings)


def mechanism_ablation(
    examples: list[dict[str, Any]], annotations: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    baseline = evaluate_mode(examples, annotations, mode="bge_only")
    rows = []
    configurations = [("bge_only", None)]
    configurations.append(("title_only", None))
    configurations.extend(("bridge_only", seed_k) for seed_k in SEED_K_VALUES)
    configurations.extend(("combined", seed_k) for seed_k in SEED_K_VALUES)

    for mode, seed_k in configurations:
        report = (
            baseline
            if mode == "bge_only"
            else evaluate_mode(
                examples,
                annotations,
                mode=mode,
                seed_k=2 if seed_k is None else seed_k,
            )
        )
        rows.append(
            {
                "mode": mode,
                "seed_k": seed_k,
                **report,
            }
        )
    return {"bge_baseline": baseline, "rows": rows}, baseline


def disambiguation_audit(
    examples: list[dict[str, Any]], annotations: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    exact_new_matches = {
        signal: {"gold_docs": 0, "distractor_docs": 0}
        for signal in ("is_title_1hop", "is_bridge")
    }
    parenthetical_count = 0
    candidate_count = 0

    for example in examples:
        annotation = annotations[example["id"]]
        ranking = example["semantic_ranking"]
        query_entities = {norm(entity) for entity in annotation["query_entities"]}
        seed_titles = ranking[:2]
        seed_set = set(seed_titles)
        bridge_entities = {
            norm(entity)
            for title in seed_titles
            for entity in annotation["document_entities"].get(title, [])
        }
        gold_titles = set(example["gold_titles"])
        for title in ranking:
            candidate_count += 1
            if TRAILING_PARENTHETICAL.search(title):
                parenthetical_count += 1
            exact_norm = norm(title)
            stripped_norm = title_norm(title, True)
            bucket = "gold_docs" if title in gold_titles else "distractor_docs"
            exact_signals = {
                "is_title_1hop": exact_norm in query_entities,
                "is_bridge": title not in seed_set and exact_norm in bridge_entities,
            }
            stripped_signals = {
                "is_title_1hop": stripped_norm in query_entities,
                "is_bridge": (
                    title not in seed_set and stripped_norm in bridge_entities
                ),
            }
            for signal in exact_new_matches:
                if not exact_signals[signal] and stripped_signals[signal]:
                    exact_new_matches[signal][bucket] += 1

    exact_report = evaluate_mode(
        examples, annotations, mode="combined", seed_k=2
    )
    stripped_report = evaluate_mode(
        examples,
        annotations,
        mode="combined",
        seed_k=2,
        strip_parenthetical=True,
    )
    return {
        "mode": "combined",
        "seed_k": 2,
        "beta": BETA,
        "candidate_documents": candidate_count,
        "candidate_titles_with_trailing_parenthetical": parenthetical_count,
        "newly_triggered_matches_after_candidate_title_stripping": exact_new_matches,
        "exact_norm_title": {
            "recall@2": exact_report["recall@2"],
            "recall@5": exact_report["recall@5"],
        },
        "strip_trailing_parenthetical_from_candidate_titles": {
            "recall@2": stripped_report["recall@2"],
            "recall@5": stripped_report["recall@5"],
            "delta_vs_exact@2": (
                stripped_report["recall@2"] - exact_report["recall@2"]
            ),
            "delta_vs_exact@5": (
                stripped_report["recall@5"] - exact_report["recall@5"]
            ),
        },
    }


def masking_ablation(
    examples: list[dict[str, Any]], annotations: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    baseline = evaluate_mode(examples, annotations, mode="bge_only")
    rows = []
    for fraction in MASK_FRACTIONS:
        seed_reports = []
        for seed in MASK_SEEDS:
            rng = random.Random(seed)
            masked_indices_by_id = {}
            for example in examples:
                candidate_count = len(example["semantic_ranking"])
                mask_count = round(candidate_count * fraction)
                masked_indices_by_id[example["id"]] = set(
                    rng.sample(range(candidate_count), mask_count)
                )
            report = evaluate_mode(
                examples,
                annotations,
                mode="combined",
                seed_k=2,
                masked_indices_by_id=masked_indices_by_id,
            )
            seed_reports.append({"seed": seed, **report})

        row: dict[str, Any] = {
            "masked_fraction": fraction,
            "seed_results": seed_reports,
            "summary": {
                "std_definition": "population standard deviation (ddof=0)",
            },
        }
        for k in TOP_KS:
            values = [result[f"recall@{k}"] for result in seed_reports]
            mean_recall = statistics.mean(values)
            row["summary"][f"mean_recall@{k}"] = mean_recall
            row["summary"][f"population_std_recall@{k}"] = statistics.pstdev(
                values
            )
            row["summary"][f"delta_vs_bge@{k}"] = (
                mean_recall - baseline[f"recall@{k}"]
            )
        rows.append(row)
    return {
        "mode": "combined",
        "seed_k": 2,
        "beta": BETA,
        "masking_behavior": (
            "Masked titles are unavailable for title/bridge candidate matching; "
            "document_entities remains available for seed documents and gold_titles "
            "are unchanged."
        ),
        "seeds": list(MASK_SEEDS),
        "bge_baseline": baseline,
        "rows": rows,
    }


def build_split_report(
    examples: list[dict[str, Any]], annotations: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    mechanism, baseline = mechanism_ablation(examples, annotations)
    return {
        "num_examples": len(examples),
        "mechanism_seed_k_ablation": mechanism,
        "disambiguation_suffix_audit": disambiguation_audit(examples, annotations),
        "title_masking_stress_test": masking_ablation(examples, annotations),
        "bge_baseline": baseline,
    }


def require_annotations(
    examples: list[dict[str, Any]], annotations: dict[str, dict[str, Any]], label: str
) -> None:
    missing = [example["id"] for example in examples if example["id"] not in annotations]
    if missing:
        raise KeyError(f"{label}: missing annotations for {len(missing)} examples")


def print_tables(splits: dict[str, dict[str, Any]]) -> None:
    print("### Mechanism and seed_k ablation")
    print(
        "| Split | Mode | seed_k | R@2 | Δ@2 | W/L/T@2 | "
        "R@5 | Δ@5 | W/L/T@5 |"
    )
    for split_name, split in splits.items():
        for row in split["mechanism_seed_k_ablation"]["rows"]:
            def wlt(k: int) -> str:
                return (
                    f"{row[f'wins@{k}']}/{row[f'losses@{k}']}/"
                    f"{row[f'ties@{k}']}"
                )

            print(
                f"| {split_name} | {row['mode']} | "
                f"{row['seed_k'] if row['seed_k'] is not None else '—'} | "
                f"{row['recall@2']:.4f} | {row['delta@2']:+.4f} | {wlt(2)} | "
                f"{row['recall@5']:.4f} | {row['delta@5']:+.4f} | {wlt(5)} |"
            )

    print("\n### Disambiguation-suffix audit")
    print(
        "| Split | Parenthetical titles | New title matches (G/D) | "
        "New bridge matches (G/D) | Exact R@2/R@5 | Stripped R@2/R@5 | Δ@2/Δ@5 |"
    )
    for split_name, split in splits.items():
        audit = split["disambiguation_suffix_audit"]
        matches = audit["newly_triggered_matches_after_candidate_title_stripping"]
        title = matches["is_title_1hop"]
        bridge = matches["is_bridge"]
        stripped = audit["strip_trailing_parenthetical_from_candidate_titles"]
        exact = audit["exact_norm_title"]
        print(
            f"| {split_name} | "
            f"{audit['candidate_titles_with_trailing_parenthetical']}/"
            f"{audit['candidate_documents']} | "
            f"{title['gold_docs']}/{title['distractor_docs']} | "
            f"{bridge['gold_docs']}/{bridge['distractor_docs']} | "
            f"{exact['recall@2']:.4f}/{exact['recall@5']:.4f} | "
            f"{stripped['recall@2']:.4f}/{stripped['recall@5']:.4f} | "
            f"{stripped['delta_vs_exact@2']:+.4f}/"
            f"{stripped['delta_vs_exact@5']:+.4f} |"
        )

    print("\n### Title-masking stress test (mean ± population std across 5 seeds)")
    print("| Split | Mask p | R@2 | Δ@2 | R@5 | Δ@5 |")
    for split_name, split in splits.items():
        for row in split["title_masking_stress_test"]["rows"]:
            summary = row["summary"]
            print(
                f"| {split_name} | {row['masked_fraction']:.2f} | "
                f"{summary['mean_recall@2']:.4f} ± "
                f"{summary['population_std_recall@2']:.4f} | "
                f"{summary['delta_vs_bge@2']:+.4f} | "
                f"{summary['mean_recall@5']:.4f} ± "
                f"{summary['population_std_recall@5']:.4f} | "
                f"{summary['delta_vs_bge@5']:+.4f} |"
            )


def main() -> None:
    hotpot_examples = load_json(HOTPOT_RETRIEVAL)["results"]
    hotpot_annotations = load_json(HOTPOT_ANNOTATIONS)
    wiki_examples = load_json(TWOWIKI_RETRIEVAL)["results"][:500]
    wiki_annotations = load_json(TWOWIKI_ANNOTATIONS)
    require_annotations(hotpot_examples, hotpot_annotations, "HotpotQA")
    require_annotations(wiki_examples, wiki_annotations, "2Wiki dev_500")

    split_examples = {
        "hotpotqa.val_500": hotpot_examples[:500],
        "hotpotqa.heldout_500": hotpot_examples[500:1000],
        "hotpotqa.full_1000": hotpot_examples,
        "2wiki.dev_500": wiki_examples,
    }
    splits = {
        name: build_split_report(examples, annotations)
        for name, examples, annotations in (
            (name, examples, wiki_annotations if name.startswith("2wiki") else hotpot_annotations)
            for name, examples in split_examples.items()
        )
    }

    wiki_assertion = splits["2wiki.dev_500"]["mechanism_seed_k_ablation"]
    wiki_combined = next(
        row
        for row in wiki_assertion["rows"]
        if row["mode"] == "combined" and row["seed_k"] == 2
    )
    wiki_wlt = (
        wiki_combined["wins@2"],
        wiki_combined["losses@2"],
        wiki_combined["ties@2"],
    )
    assert abs(wiki_combined["recall@2"] - 0.8165) <= 1e-12, (
        f"2Wiki dev_500 combined R@2 was {wiki_combined['recall@2']}, "
        "expected 0.8165"
    )
    assert wiki_wlt == (136, 19, 345), (
        f"2Wiki dev_500 combined W/L/T was {wiki_wlt}, expected (136, 19, 345)"
    )

    hotpot_combined = next(
        row
        for row in splits["hotpotqa.full_1000"]["mechanism_seed_k_ablation"]["rows"]
        if row["mode"] == "combined" and row["seed_k"] == 2
    )
    hotpot_wlt = (
        hotpot_combined["wins@2"],
        hotpot_combined["losses@2"],
        hotpot_combined["ties@2"],
    )
    assert abs(hotpot_combined["recall@2"] - 0.8250) <= 1e-12, (
        f"HotpotQA full_1000 combined R@2 was {hotpot_combined['recall@2']}, "
        "expected 0.8250"
    )
    assert hotpot_wlt == (211, 59, 730), (
        "HotpotQA full_1000 combined W/L/T was "
        f"{hotpot_wlt}, expected (211, 59, 730)"
    )

    output = {
        "configuration": {
            "beta": BETA,
            "top_k_values": list(TOP_KS),
            "normalization": "' '.join(str(x).casefold().split())",
            "tie_breaking": "original semantic_ranking order",
            "mechanism_seed_k_values": list(SEED_K_VALUES),
            "mask_fractions": list(MASK_FRACTIONS),
            "mask_seeds": list(MASK_SEEDS),
            "masking_std": "population standard deviation (ddof=0)",
            "suffix_variant": (
                "Strip trailing parenthetical from candidate titles before norm; "
                "query_entities and bridge_entities use exact norm."
            ),
            "inputs": {
                "hotpotqa_retrieval": str(HOTPOT_RETRIEVAL.relative_to(ROOT)),
                "hotpotqa_annotations": str(HOTPOT_ANNOTATIONS.relative_to(ROOT)),
                "2wiki_retrieval": str(TWOWIKI_RETRIEVAL.relative_to(ROOT)),
                "2wiki_annotations": str(TWOWIKI_ANNOTATIONS.relative_to(ROOT)),
            },
        },
        "regression_assertions": {
            "2wiki.dev_500": {
                "recall@2": wiki_combined["recall@2"],
                "wins_losses_ties@2": list(wiki_wlt),
                "passed": True,
            },
            "hotpotqa.full_1000": {
                "recall@2": hotpot_combined["recall@2"],
                "wins_losses_ties@2": list(hotpot_wlt),
                "passed": True,
            },
        },
        "splits": splits,
    }
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    print_tables(splits)
    print(f"\nSaved: {OUTPUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
