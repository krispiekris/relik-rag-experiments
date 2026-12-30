"""Evaluate locked HotpotQA reranking and reconstruct multi-entity loss rescue."""

import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
HOTPOT_RETRIEVAL = ROOT / "results/retrieval_1000.json"
HOTPOT_ANNOTATIONS = ROOT / "data/relik_annotations_1000.json"
TWOWIKI_RETRIEVAL = ROOT / "results/2wiki_retrieval_dev500_alpha_0.10.json"
TWOWIKI_ANNOTATIONS = ROOT / "data/2wiki_relik_annotations_1000.json"
LOSS_ANALYSIS_PATH = ROOT / "results/multi_entity_r2_loss_analysis.json"
HOTPOT_SWEEP_PATH = ROOT / "results/hotpotqa_combined_seed2_validation500.json"
HOTPOT_OUTPUT_PATH = ROOT / "results/hotpotqa_locked_eval_1000.json"

SEED_K = 2
BETA = 0.150
TOP_KS = (2, 5)
METHODS = (
    "bge",
    "one_hop_alpha_0.10",
    "two_hop_combined_seed2_beta0.150",
)


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def norm(value: Any) -> str:
    return " ".join(str(value).casefold().split())


def recall_at_k(ranking: list[str], gold_titles: set[str], k: int) -> float:
    return len(set(ranking[:k]) & gold_titles) / len(gold_titles) if gold_titles else 0.0


def combined_ranking(example: dict[str, Any], annotation: dict[str, Any]) -> list[str]:
    semantic_ranking = example["semantic_ranking"]
    semantic_scores = example["semantic_scores"]
    document_entities = annotation["document_entities"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    seed_titles = semantic_ranking[:SEED_K]
    seed_set = set(seed_titles)
    bridge_entities = {
        norm(entity)
        for title in seed_titles
        for entity in document_entities.get(title, [])
    }

    doc_signals = []
    for rank_index, title in enumerate(semantic_ranking):
        title_norm = norm(title)
        is_bridge = int(title not in seed_set and title_norm in bridge_entities)
        is_title_1hop = int(title_norm in query_entities)
        signal = int(bool(is_bridge or is_title_1hop))
        doc_signals.append((title, float(semantic_scores[title]), signal, rank_index))

    ranked = sorted(
        doc_signals,
        key=lambda item: (-(item[1] + BETA * item[2]), item[3]),
    )
    return [item[0] for item in ranked]


def rankings_for(
    examples: list[dict[str, Any]], annotations: dict[str, dict[str, Any]]
) -> dict[str, dict[str, list[str]]]:
    rankings = {method: {} for method in METHODS}
    for example in examples:
        query_id = example["id"]
        annotation = annotations[query_id]
        rankings["bge"][query_id] = example["semantic_ranking"]
        rankings["one_hop_alpha_0.10"][query_id] = example["hybrid_ranking"]
        rankings["two_hop_combined_seed2_beta0.150"][query_id] = combined_ranking(
            example, annotation
        )
    return rankings


def evaluate_examples(
    examples: list[dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
    rankings: dict[str, dict[str, list[str]]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, list[str]]]]:
    if rankings is None:
        rankings = rankings_for(examples, annotations)
    count = len(examples)
    baseline_sums = {
        k: sum(
            recall_at_k(rankings["bge"][example["id"]], set(example["gold_titles"]), k)
            for example in examples
        )
        for k in TOP_KS
    }
    report: dict[str, dict[str, Any]] = {}

    for method in METHODS:
        method_report: dict[str, Any] = {}
        for k in TOP_KS:
            recall_sum = 0.0
            wins = losses = ties = 0
            for example in examples:
                query_id = example["id"]
                gold_titles = set(example["gold_titles"])
                bge_recall = recall_at_k(rankings["bge"][query_id], gold_titles, k)
                method_recall = recall_at_k(rankings[method][query_id], gold_titles, k)
                recall_sum += method_recall
                if method_recall > bge_recall:
                    wins += 1
                elif method_recall < bge_recall:
                    losses += 1
                else:
                    ties += 1

            mean_recall = recall_sum / count
            baseline_recall = baseline_sums[k] / count
            method_report[f"recall@{k}"] = mean_recall
            method_report[f"delta@{k}"] = mean_recall - baseline_recall
            method_report[f"wins@{k}"] = wins
            method_report[f"losses@{k}"] = losses
            method_report[f"ties@{k}"] = ties
        report[method] = method_report
    return report, rankings


def validate_2wiki_scoring() -> dict[str, Any]:
    data = load_json(TWOWIKI_RETRIEVAL)
    examples = data["results"][:500]
    annotations = load_json(TWOWIKI_ANNOTATIONS)
    if len(examples) != 500:
        raise AssertionError(f"Expected 500 2Wiki dev examples, found {len(examples)}")

    report, _ = evaluate_examples(examples, annotations)
    two_hop = report["two_hop_combined_seed2_beta0.150"]
    actual_recall = two_hop["recall@2"]
    actual_wlt = (
        two_hop["wins@2"],
        two_hop["losses@2"],
        two_hop["ties@2"],
    )
    if abs(actual_recall - 0.8165) > 1e-12:
        raise AssertionError(f"2Wiki combined R@2 was {actual_recall}, expected 0.8165")
    if actual_wlt != (136, 19, 345):
        raise AssertionError(f"2Wiki combined W/L/T was {actual_wlt}, expected (136, 19, 345)")
    return {
        "validated": True,
        "num_examples": len(examples),
        "recall@2": actual_recall,
        "wins_losses_ties@2": list(actual_wlt),
    }


def validate_hotpot_saved_sweep(
    val_report: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    if not HOTPOT_SWEEP_PATH.exists():
        return {
            "validated_against_saved_500_query_sweep": False,
            "note": (
                "No saved HotpotQA combined seed2 beta 0.150 validation500 sweep "
                "file was found."
            ),
        }

    sweep = load_json(HOTPOT_SWEEP_PATH)
    configuration = sweep["configuration"]
    if (
        configuration["dataset_name"] != "hotpotqa"
        or configuration["mode"] != "combined"
        or configuration["seed_k"] != SEED_K
        or configuration["num_examples"] != 500
    ):
        raise AssertionError("Saved HotpotQA sweep configuration does not match val_500")
    saved_row = next(row for row in sweep["results"] if row["beta"] == BETA)
    actual = val_report["two_hop_combined_seed2_beta0.150"]
    actual_wlt = (actual["wins@2"], actual["losses@2"], actual["ties@2"])
    saved_wlt = (
        saved_row["wins@2"],
        saved_row["losses@2"],
        saved_row["ties@2"],
    )
    if abs(actual["recall@2"] - saved_row["recall@2"]) > 1e-12:
        raise AssertionError("Reconstructed HotpotQA val_500 R@2 differs from saved sweep")
    if actual_wlt != saved_wlt:
        raise AssertionError("Reconstructed HotpotQA val_500 W/L/T differs from saved sweep")
    return {
        "validated_against_saved_500_query_sweep": True,
        "validation_split": "val_500",
        "saved_sweep": str(HOTPOT_SWEEP_PATH.relative_to(ROOT)),
        "r2_recall": actual["recall@2"],
        "r2_wins_losses_ties": list(actual_wlt),
        "saved_sweep_r2_recall": saved_row["recall@2"],
        "saved_sweep_r2_wins_losses_ties": list(saved_wlt),
    }


def build_hotpot_rescue(
    examples: list[dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
    analysis: dict[str, Any],
    rankings: dict[str, dict[str, list[str]]],
    reconstruction_validation: dict[str, Any],
) -> dict[str, Any]:
    hotpot_analysis = analysis["datasets"]["hotpotqa"]
    source_losses = hotpot_analysis["loss_queries"]
    expected_loss_count = hotpot_analysis["r2_loss_count"]
    if expected_loss_count != 55 or len(source_losses) != expected_loss_count:
        raise AssertionError(
            f"Expected 55 recorded HotpotQA multi-entity R@2 losses, "
            f"found count={expected_loss_count}, records={len(source_losses)}"
        )

    examples_by_id = {example["id"]: example for example in examples}
    if len(examples_by_id) != 1000:
        raise AssertionError(f"Expected 1000 HotpotQA examples, found {len(examples_by_id)}")
    computed_loss_ids = set()
    for example in examples:
        query_id = example["id"]
        if len(annotations[query_id]["query_entities"]) < 2:
            continue
        gold_titles = set(example["gold_titles"])
        bge_recall = recall_at_k(rankings["bge"][query_id], gold_titles, 2)
        one_hop_recall = recall_at_k(
            rankings["one_hop_alpha_0.10"][query_id], gold_titles, 2
        )
        if one_hop_recall < bge_recall:
            computed_loss_ids.add(query_id)
    recorded_loss_ids = {row["id"] for row in source_losses}
    if computed_loss_ids != recorded_loss_ids:
        raise AssertionError(
            "Recomputed HotpotQA multi-entity R@2 loss IDs differ from analysis: "
            f"computed={len(computed_loss_ids)}, recorded={len(recorded_loss_ids)}"
        )

    cause_counts = {
        bucket["cause"]: bucket["count"] for bucket in hotpot_analysis["buckets"]
    }
    causes = list(cause_counts)
    by_cause = {
        cause: {"rescued": 0, "losses": 0, "strictly_improved": 0}
        for cause in causes
    }
    loss_queries = []

    for source_loss in source_losses:
        query_id = source_loss["id"]
        example = examples_by_id[query_id]
        gold_titles = set(example["gold_titles"])
        bge_recall = recall_at_k(rankings["bge"][query_id], gold_titles, 2)
        one_hop_recall = recall_at_k(
            rankings["one_hop_alpha_0.10"][query_id], gold_titles, 2
        )
        two_hop_ranking = rankings["two_hop_combined_seed2_beta0.150"][query_id]
        two_hop_recall = recall_at_k(two_hop_ranking, gold_titles, 2)
        cause = source_loss["cause"]
        if cause not in by_cause:
            raise AssertionError(f"Unexpected HotpotQA loss cause: {cause}")
        rescued = two_hop_recall >= bge_recall
        strictly_improved = two_hop_recall > one_hop_recall
        cause_counts_for_query = by_cause[cause]
        cause_counts_for_query["losses"] += 1
        cause_counts_for_query["rescued"] += int(rescued)
        cause_counts_for_query["strictly_improved"] += int(strictly_improved)
        loss_queries.append(
            {
                "id": query_id,
                "cause": cause,
                "bge_recall_at_2": bge_recall,
                "one_hop_recall_at_2": one_hop_recall,
                "two_hop_recall_at_2": two_hop_recall,
                "rescued_to_at_least_bge": rescued,
                "strictly_improved_over_one_hop": strictly_improved,
                "two_hop_top2": two_hop_ranking[:2],
            }
        )

    if {cause: value["losses"] for cause, value in by_cause.items()} != cause_counts:
        raise AssertionError("HotpotQA loss cause counts differ from the analysis buckets")
    return {
        "source_sweep": (
            str(HOTPOT_SWEEP_PATH.relative_to(ROOT))
            if HOTPOT_SWEEP_PATH.exists()
            else None
        ),
        "mode": "combined",
        "seed_k": SEED_K,
        "beta": BETA,
        "per_query_ranking_reconstructed": True,
        "reconstruction_validation": reconstruction_validation,
        "sweep_validation_note": (
            "The saved HotpotQA combined seed2 beta 0.150 sweep validates val_500 "
            "only. No saved heldout_500 or full_1000 HotpotQA sweep was present; "
            "those splits and the 1000-query rescue results are reconstructed "
            "from per-query rankings."
        ),
        "one_hop_r2_loss_queries": expected_loss_count,
        "rescued_to_at_least_bge": sum(
            item["rescued_to_at_least_bge"] for item in loss_queries
        ),
        "strictly_improved_over_one_hop": sum(
            item["strictly_improved_over_one_hop"] for item in loss_queries
        ),
        "by_cause": by_cause,
        "loss_queries": loss_queries,
    }


def make_split_report(
    examples: list[dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, list[str]]]]:
    report, rankings = evaluate_examples(examples, annotations)
    return {
        "num_examples": len(examples),
        "methods": report,
    }, rankings


def print_summary(
    splits: dict[str, dict[str, Any]], rescue: dict[str, Any]
) -> None:
    print("HotpotQA split metrics")
    print(
        f"{'split':<12} {'method':<39} {'R@2':>7} {'Δ@2':>8} {'W/L/T@2':>15} "
        f"{'R@5':>7} {'Δ@5':>8} {'W/L/T@5':>15}"
    )
    for split_name, split in splits.items():
        for method, metrics in split["methods"].items():
            print(
                f"{split_name:<12} {method:<39} "
                f"{metrics['recall@2']:>7.4f} {metrics['delta@2']:>+8.4f} "
                f"{metrics['wins@2']}/{metrics['losses@2']}/{metrics['ties@2']: <7} "
                f"{metrics['recall@5']:>7.4f} {metrics['delta@5']:>+8.4f} "
                f"{metrics['wins@5']}/{metrics['losses@5']}/{metrics['ties@5']}"
            )
    print("\nHotpotQA 2-hop rescue by cause (55 one-hop R@2 losses)")
    print(f"{'cause':<42} {'rescued':>8} {'losses':>8} {'improved':>10}")
    for cause, counts in rescue["by_cause"].items():
        print(
            f"{cause:<42} {counts['rescued']:>8} {counts['losses']:>8} "
            f"{counts['strictly_improved']:>10}"
        )
    print(
        f"{'TOTAL':<42} {rescue['rescued_to_at_least_bge']:>8} "
        f"{rescue['one_hop_r2_loss_queries']:>8} "
        f"{rescue['strictly_improved_over_one_hop']:>10}"
    )


def main() -> None:
    hotpot_data = load_json(HOTPOT_RETRIEVAL)
    hotpot_examples = hotpot_data["results"]
    annotations = load_json(HOTPOT_ANNOTATIONS)
    if len(hotpot_examples) != 1000:
        raise AssertionError(
            f"Expected 1000 HotpotQA retrieval examples, found {len(hotpot_examples)}"
        )
    for example in hotpot_examples:
        if example["id"] not in annotations:
            raise KeyError(f"Missing HotpotQA annotation for {example['id']}")

    split_ranges = {
        "val_500": (0, 500),
        "heldout_500": (500, 1000),
        "full_1000": (0, 1000),
    }
    split_reports = {}
    full_rankings = None
    for split_name, (start, end) in split_ranges.items():
        split_report, rankings = make_split_report(
            hotpot_examples[start:end], annotations
        )
        split_report["indices"] = [start, end]
        split_reports[split_name] = split_report
        if split_name == "full_1000":
            full_rankings = rankings
    assert full_rankings is not None

    val_report = split_reports["val_500"]["methods"]
    saved_sweep_validation = validate_hotpot_saved_sweep(val_report)
    two_wiki_validation = validate_2wiki_scoring()

    analysis = load_json(LOSS_ANALYSIS_PATH)
    rescue = build_hotpot_rescue(
        hotpot_examples,
        annotations,
        analysis,
        full_rankings,
        saved_sweep_validation,
    )
    analysis["hotpotqa_two_hop_rescue"] = rescue
    with LOSS_ANALYSIS_PATH.open("w", encoding="utf-8") as file:
        json.dump(analysis, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")

    output = {
        "configuration": {
            "dataset_name": "hotpotqa",
            "retrieval_results": str(HOTPOT_RETRIEVAL.relative_to(ROOT)),
            "relik_annotations": str(HOTPOT_ANNOTATIONS.relative_to(ROOT)),
            "mode": "combined",
            "seed_k": SEED_K,
            "beta": BETA,
            "top_k_values": list(TOP_KS),
            "normalization": "' '.join(str(x).casefold().split())",
            "tie_breaking": "original semantic_ranking order",
        },
        "two_wiki_dev500_assertion": two_wiki_validation,
        "hotpotqa_saved_sweep_validation": saved_sweep_validation,
        "splits": split_reports,
    }
    with HOTPOT_OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(output, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")
    print_summary(split_reports, rescue)
    print(f"\nSaved: {HOTPOT_OUTPUT_PATH.relative_to(ROOT)}")
    print(f"Updated: {LOSS_ANALYSIS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
