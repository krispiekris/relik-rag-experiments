"""Generate publication tables and paired statistical tests from cached rankings."""

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from eval_hotpot_locked_and_rescue import (
    BETA as LOCKED_BETA,
    SEED_K,
    TOP_KS,
    combined_ranking,
    load_json,
    recall_at_k,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
HOTPOT_RETRIEVAL = RESULTS / "retrieval_1000.json"
HOTPOT_ANNOTATIONS = ROOT / "data/relik_annotations_1000.json"
HOTPOT_LOCKED = RESULTS / "hotpotqa_locked_eval_1000.json"
TWOWIKI_RETRIEVAL = RESULTS / "2wiki_retrieval_dev500_alpha_0.10.json"
TWOWIKI_ANNOTATIONS = ROOT / "data/2wiki_relik_annotations_1000.json"

METHOD_LABELS = {
    "bge": "BGE",
    "one_hop": "One-hop ($\\alpha=0.10$)",
    "two_hop_combined": "Two-hop combined ($\\beta=0.150$)",
}
PAIRWISE_COMPARISONS = (
    ("one_hop", "bge"),
    ("two_hop_combined", "bge"),
    ("two_hop_combined", "one_hop"),
)
BETAS = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
N_BOOT = 10_000
BOOTSTRAP_SEED = 42


def _recall_values(
    example: dict[str, Any], rankings: dict[str, list[str]]
) -> dict[str, dict[str, float]]:
    gold_titles = set(example["gold_titles"])
    return {
        method: {
            f"recall@{k}": recall_at_k(rankings[method], gold_titles, k)
            for k in TOP_KS
        }
        for method in ("bge", "one_hop", "two_hop_combined")
    }


def rerank_combined_at_beta(
    example: dict[str, Any], annotation: dict[str, Any], beta: float
) -> list[str]:
    """Apply the sweep's score boost and stable semantic-rank tie break."""
    semantic_ranking = example["semantic_ranking"]
    semantic_scores = example["semantic_scores"]
    document_entities = annotation["document_entities"]
    query_entities = {
        " ".join(str(entity).casefold().split())
        for entity in annotation["query_entities"]
    }
    seed_titles = semantic_ranking[:SEED_K]
    seed_set = set(seed_titles)
    bridge_entities = {
        " ".join(str(entity).casefold().split())
        for title in seed_titles
        for entity in document_entities.get(title, [])
    }

    doc_signals = []
    for rank_index, title in enumerate(semantic_ranking):
        title_norm = " ".join(str(title).casefold().split())
        is_bridge = int(title not in seed_set and title_norm in bridge_entities)
        is_title_1hop = int(title_norm in query_entities)
        signal = int(bool(is_bridge or is_title_1hop))
        doc_signals.append(
            (title, float(semantic_scores[title]), signal, rank_index)
        )

    ranked = sorted(
        doc_signals,
        key=lambda item: (-(item[1] + beta * item[2]), item[3]),
    )
    return [item[0] for item in ranked]


def _make_rankings(
    example: dict[str, Any], annotation: dict[str, Any]
) -> dict[str, list[str]]:
    if "hybrid_ranking" not in example:
        raise KeyError(f"Missing one-hop hybrid_ranking for query {example['id']}")
    # The locked evaluator is the source of truth for the beta=0.150 ranking.
    locked_ranking = combined_ranking(example, annotation)
    assert locked_ranking == rerank_combined_at_beta(example, annotation, LOCKED_BETA)
    return {
        "bge": example["semantic_ranking"],
        "one_hop": example["hybrid_ranking"],
        "two_hop_combined": locked_ranking,
    }


def _sign_test_p_value(wins: int, losses: int) -> float:
    """Exact two-sided binomial sign-test p-value evaluated in log space."""
    non_ties = wins + losses
    if non_ties == 0:
        return 1.0
    tail = min(wins, losses)
    log_terms = [
        math.lgamma(non_ties + 1)
        - math.lgamma(index + 1)
        - math.lgamma(non_ties - index + 1)
        - non_ties * math.log(2)
        for index in range(tail + 1)
    ]
    peak = max(log_terms)
    log_tail_probability = peak + math.log(
        sum(math.exp(value - peak) for value in log_terms)
    )
    return min(1.0, 2.0 * math.exp(log_tail_probability))


def _paired_bootstrap_ci(deltas: list[float]) -> list[float]:
    samples = np.asarray(deltas, dtype=np.float64)
    if len(samples) == 0:
        raise ValueError("Cannot bootstrap an empty split")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(samples), size=(N_BOOT, len(samples)))
    bootstrap_means = samples[draws].mean(axis=1)
    return [
        float(np.quantile(bootstrap_means, 0.025)),
        float(np.quantile(bootstrap_means, 0.975)),
    ]


def _summarize_split(examples: list[dict[str, Any]], annotations: dict[str, Any]):
    if not examples:
        raise ValueError("Cannot summarize an empty split")

    query_scores = []
    per_method_values = {
        method: {f"recall@{k}": [] for k in TOP_KS}
        for method in ("bge", "one_hop", "two_hop_combined")
    }
    for example in examples:
        query_id = example["id"]
        if query_id not in annotations:
            raise KeyError(f"Missing annotation for query {query_id}")
        rankings = _make_rankings(example, annotations[query_id])
        scores = _recall_values(example, rankings)
        query_scores.append({"id": query_id, "methods": scores})
        for method in per_method_values:
            for k in TOP_KS:
                per_method_values[method][f"recall@{k}"].append(
                    scores[method][f"recall@{k}"]
                )

    method_summaries = {}
    for method, values in per_method_values.items():
        method_summaries[method] = {
            f"recall@{k}": float(np.mean(values[f"recall@{k}"]))
            for k in TOP_KS
        }

    comparisons = {}
    for left, right in PAIRWISE_COMPARISONS:
        comparison_name = f"{left}_vs_{right}"
        metrics = {}
        for k in TOP_KS:
            metric = f"recall@{k}"
            deltas = [
                scores["methods"][left][metric] - scores["methods"][right][metric]
                for scores in query_scores
            ]
            wins = sum(delta > 0 for delta in deltas)
            losses = sum(delta < 0 for delta in deltas)
            metrics[metric] = {
                "mean_delta": float(np.mean(deltas)),
                "wins": wins,
                "losses": losses,
                "ties": len(deltas) - wins - losses,
                "bootstrap_95_ci": _paired_bootstrap_ci(deltas),
                "sign_test_p_value": _sign_test_p_value(wins, losses),
            }
        comparisons[comparison_name] = metrics

    return {
        "status": "complete",
        "num_examples": len(examples),
        "methods": method_summaries,
        "pairwise_comparisons": comparisons,
        "per_query": query_scores,
    }


def _assert_hotpot_parity(
    split_reports: dict[str, dict[str, Any]], locked_output: dict[str, Any]
) -> None:
    method_names = {
        "bge": "bge",
        "one_hop": "one_hop_alpha_0.10",
        "two_hop_combined": "two_hop_combined_seed2_beta0.150",
    }
    for split_name, report in split_reports.items():
        expected_split = locked_output["splits"][split_name]
        if report["num_examples"] != expected_split["num_examples"]:
            raise AssertionError(f"HotpotQA {split_name} query count differs")
        for method, expected_method in method_names.items():
            actual = report["methods"][method]
            expected = expected_split["methods"][expected_method]
            for k in TOP_KS:
                metric = f"recall@{k}"
                actual_recall = actual[metric]
                expected_recall = expected[metric]
                if not math.isclose(
                    actual_recall, expected_recall, rel_tol=0.0, abs_tol=1e-12
                ):
                    raise AssertionError(
                        f"HotpotQA {split_name} {method} {metric} differs: "
                        f"{actual_recall} != {expected_recall}"
                    )
                if method == "bge":
                    actual_wlt = (0, 0, report["num_examples"])
                else:
                    result = report["pairwise_comparisons"][f"{method}_vs_bge"][metric]
                    actual_wlt = (
                        result["wins"],
                        result["losses"],
                        result["ties"],
                    )
                expected_wlt = (
                    expected[f"wins@{k}"],
                    expected[f"losses@{k}"],
                    expected[f"ties@{k}"],
                )
                if actual_wlt != expected_wlt:
                    raise AssertionError(
                        f"HotpotQA {split_name} {method} {metric} W/L/T differs"
                    )


def _format_recall(value: float) -> str:
    return f"{value:.4f}"


def _comparison_rows(datasets: dict[str, Any]):
    for dataset_name, dataset in datasets.items():
        for split_name, split in dataset["splits"].items():
            if split["status"] != "complete":
                continue
            for comparison_name, metrics in split["pairwise_comparisons"].items():
                for metric, result in metrics.items():
                    yield dataset_name, split_name, comparison_name, metric, result


def _write_markdown(datasets: dict[str, Any], path: Path) -> None:
    lines = [
        "# Retrieval recall and pairwise significance",
        "",
        "Recall is macro-averaged per query over gold titles. Confidence intervals "
        "are paired bootstrap percentile intervals (10,000 resamples; seed 42); "
        "p-values are exact two-sided sign tests excluding ties.",
        "",
        "## Main recall table",
        "",
        "| Dataset | Split | Method | R@2 | R@5 |",
        "|---|---|---|---:|---:|",
    ]
    for dataset_name, dataset in datasets.items():
        for split_name, split in dataset["splits"].items():
            if split["status"] != "complete":
                continue
            for method, label in METHOD_LABELS.items():
                values = split["methods"][method]
                lines.append(
                    f"| {dataset_name} | {split_name} | {label} | "
                    f"{_format_recall(values['recall@2'])} | "
                    f"{_format_recall(values['recall@5'])} |"
                )
    lines.extend(
        [
            "",
            "## Pairwise significance table",
            "",
            "Mean delta is the first method minus the second method. W/L/T counts "
            "are computed per query.",
            "",
            "| Dataset | Split | Comparison | Metric | Mean delta | Paired bootstrap 95% CI | W/L/T | Exact sign-test p |",
            "|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for dataset_name, split_name, comparison, metric, result in _comparison_rows(
        datasets
    ):
        left, right = comparison.split("_vs_", 1)
        ci_low, ci_high = result["bootstrap_95_ci"]
        lines.append(
            f"| {dataset_name} | {split_name} | {left.replace('_', ' ')} vs "
            f"{right.replace('_', ' ')} | {metric} | "
            f"{result['mean_delta']:+.4f} | [{ci_low:+.4f}, {ci_high:+.4f}] | "
            f"{result['wins']}/{result['losses']}/{result['ties']} | "
            f"{result['sign_test_p_value']:.4g} |"
        )
    twiki = datasets["2wiki"]
    if twiki["status"] == "incomplete_cache":
        lines.extend(["", f"**2Wiki cache note:** {twiki['note']}"])
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_latex(datasets: dict[str, Any], path: Path) -> None:
    lines = [
        "% Generated by src/stats_and_tables.py",
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Per-query macro-averaged retrieval recall.}",
        r"\begin{tabular}{ll lrr}",
        r"\toprule",
        r"Dataset & Split & Method & R@2 & R@5 \\",
        r"\midrule",
    ]
    for dataset_name, dataset in datasets.items():
        for split_name, split in dataset["splits"].items():
            if split["status"] != "complete":
                continue
            for method, label in METHOD_LABELS.items():
                values = split["methods"][method]
                latex_label = label.replace(
                    "($\\alpha=0.10$)", r"($\alpha=0.10$)"
                ).replace("($\\beta=0.150$)", r"($\beta=0.150$)")
                lines.append(
                    f"{dataset_name} & {split_name} & {latex_label} & "
                    f"{values['recall@2']:.4f} & {values['recall@5']:.4f} \\\\"
                )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table*}",
            "",
            r"\begin{table*}[t]",
            r"\centering",
            r"\caption{Paired comparisons; mean deltas are first method minus second.}",
            r"\begin{tabular}{ll l l r c c r}",
            r"\toprule",
            r"Dataset & Split & Comparison & Metric & Mean $\Delta$ & 95\% CI & W/L/T & $p$-value \\",
            r"\midrule",
        ]
    )
    for dataset_name, split_name, comparison, metric, result in _comparison_rows(
        datasets
    ):
        left, right = comparison.split("_vs_", 1)
        low, high = result["bootstrap_95_ci"]
        lines.append(
            f"{dataset_name} & {split_name} & {left.replace('_', ' ')} vs. "
            f"{right.replace('_', ' ')} & {metric.replace('@', '@')} & "
            f"{result['mean_delta']:+.4f} & "
            f"[{low:+.4f}, {high:+.4f}] & "
            f"{result['wins']}/{result['losses']}/{result['ties']} & "
            f"{result['sign_test_p_value']:.4g} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    if datasets["2wiki"]["status"] == "incomplete_cache":
        lines.extend(
            [
                r"\par\noindent\footnotesize{Note: 2Wiki heldout\_500 and "
                r"full\_1000 are pending cache completion. "
                + datasets["2wiki"]["note"].replace("_", r"\_")
                + "}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def _make_beta_sweep(
    examples: list[dict[str, Any]], annotations: dict[str, Any]
) -> dict[str, list[float]]:
    sums = {f"recall@{k}": [0.0] * len(BETAS) for k in TOP_KS}
    for example in examples:
        annotation = annotations[example["id"]]
        gold_titles = set(example["gold_titles"])
        for index, beta in enumerate(BETAS):
            ranking = rerank_combined_at_beta(example, annotation, beta)
            for k in TOP_KS:
                sums[f"recall@{k}"][index] += recall_at_k(ranking, gold_titles, k)
    count = len(examples)
    return {
        metric: [value / count for value in values]
        for metric, values in sums.items()
    }


def _write_beta_figures(beta_data: dict[str, Any]) -> dict[str, Any]:
    if importlib.util.find_spec("matplotlib") is None:
        return {
            "status": "skipped",
            "reason": "matplotlib is not installed in the uv environment",
            "files": [],
        }

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for axis, metric in zip(axes, ("recall@2", "recall@5")):
        for dataset_split, values in beta_data.items():
            axis.plot(BETAS, values[metric], marker="o", label=dataset_split)
        axis.axvline(LOCKED_BETA, linestyle="--", color="black", linewidth=1)
        axis.set_title(metric.replace("recall@", "R@"))
        axis.set_xlabel(r"$\beta$")
        axis.set_ylabel("Recall")
        axis.set_xticks(BETAS)
        axis.grid(True, alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    png_path = RESULTS / "fig_beta_sweep.png"
    pdf_path = RESULTS / "fig_beta_sweep.pdf"
    figure.savefig(png_path, dpi=300, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    return {
        "status": "generated",
        "files": [
            str(png_path.relative_to(ROOT)),
            str(pdf_path.relative_to(ROOT)),
        ],
    }


def main() -> None:
    hotpot_examples = load_json(HOTPOT_RETRIEVAL)["results"]
    hotpot_annotations = load_json(HOTPOT_ANNOTATIONS)
    locked_output = load_json(HOTPOT_LOCKED)
    if len(hotpot_examples) != 1000:
        raise AssertionError(f"Expected 1000 HotpotQA queries, got {len(hotpot_examples)}")

    hotpot_splits = {}
    for split_name, (start, end) in {
        "val_500": (0, 500),
        "heldout_500": (500, 1000),
        "full_1000": (0, 1000),
    }.items():
        report = _summarize_split(hotpot_examples[start:end], hotpot_annotations)
        report["indices"] = [start, end]
        hotpot_splits[split_name] = report
    _assert_hotpot_parity(hotpot_splits, locked_output)

    twiki_data = load_json(TWOWIKI_RETRIEVAL)["results"]
    twiki_annotations = load_json(TWOWIKI_ANNOTATIONS)
    twiki_splits = {}
    if len(twiki_data) >= 500 and all(
        example["id"] in twiki_annotations for example in twiki_data[:500]
    ):
        twiki_splits["dev_500"] = _summarize_split(
            twiki_data[:500], twiki_annotations
        )
        twiki_splits["dev_500"]["indices"] = [0, 500]
        dev_two_hop = twiki_splits["dev_500"]["methods"]["two_hop_combined"]
        dev_comparison = twiki_splits["dev_500"]["pairwise_comparisons"][
            "two_hop_combined_vs_bge"
        ]["recall@2"]
        if not math.isclose(
            dev_two_hop["recall@2"], 0.8165, rel_tol=0.0, abs_tol=1e-12
        ):
            raise AssertionError(
                f"2Wiki dev_500 combined R@2 was {dev_two_hop['recall@2']}, "
                "expected 0.8165"
            )
        actual_wlt = (
            dev_comparison["wins"],
            dev_comparison["losses"],
            dev_comparison["ties"],
        )
        if actual_wlt != (136, 19, 345):
            raise AssertionError(
                f"2Wiki dev_500 combined W/L/T was {actual_wlt}, "
                "expected (136, 19, 345)"
            )

    twiki_complete = len(twiki_data) >= 1000 and all(
        example["id"] in twiki_annotations for example in twiki_data[:1000]
    )
    if twiki_complete:
        twiki_splits["heldout_500"] = _summarize_split(
            twiki_data[500:1000], twiki_annotations
        )
        twiki_splits["heldout_500"]["indices"] = [500, 1000]
        twiki_splits["full_1000"] = _summarize_split(
            twiki_data[:1000], twiki_annotations
        )
        twiki_splits["full_1000"]["indices"] = [0, 1000]
        twiki_status = "complete"
        twiki_note = None
    else:
        twiki_status = "incomplete_cache"
        missing_annotations = sum(
            example["id"] not in twiki_annotations for example in twiki_data
        )
        twiki_note = (
            f"Cache coverage is incomplete: retrieval cache contains "
            f"{len(twiki_data)} queries and annotation cache contains "
            f"{len(twiki_annotations)} entries "
            f"({missing_annotations} retrieval queries lack annotations)."
        )
        for name, indices in (("heldout_500", [500, 1000]), ("full_1000", [0, 1000])):
            twiki_splits[name] = {
                "status": "incomplete_cache",
                "indices": indices,
                "note": twiki_note,
            }

    beta_data = {
        "HotpotQA val_500": _make_beta_sweep(
            hotpot_examples[:500], hotpot_annotations
        ),
        "HotpotQA heldout_500": _make_beta_sweep(
            hotpot_examples[500:1000], hotpot_annotations
        ),
    }
    if "dev_500" in twiki_splits:
        beta_data["2Wiki dev_500"] = _make_beta_sweep(
            twiki_data[:500], twiki_annotations
        )

    output = {
        "configuration": {
            "seed_k": SEED_K,
            "locked_beta": LOCKED_BETA,
            "one_hop_alpha": 0.10,
            "top_k_values": list(TOP_KS),
            "bootstrap": {
                "method": "paired percentile bootstrap",
                "n_boot": N_BOOT,
                "seed": BOOTSTRAP_SEED,
                "percentiles": [2.5, 97.5],
            },
            "sign_test": "exact two-sided binomial test on non-tied wins/losses",
            "reranker_tie_breaking": "original semantic_ranking order",
        },
        "datasets": {
            "hotpotqa": {"status": "complete", "splits": hotpot_splits},
            "2wiki": {
                "status": twiki_status,
                "note": twiki_note,
                "splits": twiki_splits,
            },
        },
        "beta_sweep": {
            "betas": list(BETAS),
            "series": beta_data,
        },
        "figures": _write_beta_figures(beta_data),
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    summary_path = RESULTS / "paper_stats_summary.json"
    summary_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_markdown(output["datasets"], RESULTS / "paper_tables.md")
    _write_latex(output["datasets"], RESULTS / "paper_tables.tex")
    print(f"Saved {summary_path.relative_to(ROOT)}")
    print(f"Figures: {output['figures']['status']}")
    if output["figures"]["status"] == "skipped":
        print(output["figures"]["reason"])
    if twiki_note:
        print(twiki_note)


if __name__ == "__main__":
    main()
