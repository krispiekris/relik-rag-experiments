"""Reverse transfer and HotpotQA 5-fold hyperparameter stability."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))
from eval_graph_and_weighted_baselines import (
    combined_ranking,
    seed_weighted_ranking,
)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def recall(ranking, gold, k):
    return len(set(ranking[:k]) & set(gold)) / len(set(gold)) if gold else 0.0


def full_support(ranking, gold):
    return float(set(gold).issubset(set(ranking[:2]))) if gold else 0.0


def ndcg(ranking, gold, k=5):
    gold_set = set(gold)
    dcg = sum(1.0 / np.log2(i + 1) for i, title in enumerate(ranking[:k], 1) if title in gold_set)
    ideal = sum(1.0 / np.log2(i + 1) for i in range(1, min(k, len(gold_set)) + 1))
    return float(dcg / ideal) if ideal else 0.0


def split_data(dataset):
    if dataset == "hotpotqa":
        examples = load(ROOT / "data/hotpotqa_validation_1000.json")["examples"]
        retrieval = {r["id"]: r for r in load(ROOT / "results/retrieval_1000.json")["results"]}
        annotations = load(ROOT / "data/relik_annotations_1000.json")
        return {
            "val_500": examples[:500],
            "heldout_500": examples[500:],
            "full_1000": examples,
        }, retrieval, annotations
    manifest = load(ROOT / "data/2wiki_dev_500_manifest.json")
    all_examples = {r["id"]: r for r in load(ROOT / "data/2wiki_dev_1000.json")["examples"]}
    examples = [all_examples[qid] for qid in manifest["ids"]]
    retrieval = {r["id"]: r for r in load(ROOT / "results/2wiki_retrieval_dev500_alpha_0.10.json")["results"]}
    annotations = load(ROOT / "data/2wiki_relik_annotations_1000.json")
    return {"dev_500": examples}, retrieval, annotations


def evaluate(examples, retrieval, annotations, method, params):
    rankings = {}
    for e in examples:
        ret, ann = retrieval[e["id"]], annotations[e["id"]]
        if method == "two_hop_combined":
            rankings[e["id"]] = combined_ranking(ret, ann, beta=params["beta"], seed_k=params["seed_k"])
        else:
            rankings[e["id"]] = seed_weighted_ranking(ret, ann, params["beta"], params["w2"])
    r2 = sum(recall(rankings[e["id"]], e["gold_titles"], 2) for e in examples) / len(examples)
    r5 = sum(recall(rankings[e["id"]], e["gold_titles"], 5) for e in examples) / len(examples)
    fs2 = sum(full_support(rankings[e["id"]], e["gold_titles"]) for e in examples) / len(examples)
    n5 = sum(ndcg(rankings[e["id"]], e["gold_titles"], 5) for e in examples) / len(examples)
    return {"R@2": r2, "R@5": r5, "FS@2": fs2, "NDCG@5": n5}


def tune(examples, retrieval, annotations, method, grid):
    best_params, best_row, best_key = None, None, None
    for params in grid:
        row = evaluate(examples, retrieval, annotations, method, params)
        key = (-row["R@2"], -row["R@5"],
               tuple(sorted((str(k), str(v)) for k, v in params.items())))
        if best_key is None or key < best_key:
            best_key, best_params, best_row = key, params, row
    return best_params, best_row


def grid(method):
    if method == "two_hop_combined":
        return [{"seed_k": seed_k, "beta": beta} for seed_k in (1, 2, 3) for beta in (i / 100 for i in range(5, 31, 5))]
    return [{"w2": w2, "beta": beta} for w2 in (0.0, 0.15, 0.25, 0.40, 0.50, 0.75) for beta in (0.10, 0.15, 0.20)]


def main():
    wiki_splits, wiki_ret, wiki_ann = split_data("2wiki")
    wiki_dev = wiki_splits["dev_500"]
    reverse = {}
    reverse_params = {}
    for method in ("two_hop_combined", "seed_weighted"):
        params, dev_row = tune(wiki_dev, wiki_ret, wiki_ann, method, grid(method))
        reverse_params[method] = params
        hotpot_splits, hotpot_ret, hotpot_ann = split_data("hotpotqa")
        reverse[method] = {
            "tuned_on_2wiki": dev_row,
            "heldout_500": evaluate(hotpot_splits["heldout_500"], hotpot_ret, hotpot_ann, method, params),
            "full_1000": evaluate(hotpot_splits["full_1000"], hotpot_ret, hotpot_ann, method, params),
        }

    hotpot_splits, hotpot_ret, hotpot_ann = split_data("hotpotqa")
    full = hotpot_splits["full_1000"]
    folds = []
    for fold in range(5):
        test = full[fold * 200:(fold + 1) * 200]
        train = full[:fold * 200] + full[(fold + 1) * 200:]
        fold_row = {"fold": fold + 1, "train_size": len(train), "test_size": len(test)}
        fold_row["selected"] = {}
        fold_row["oof_metrics"] = {}
        for method in ("two_hop_combined", "seed_weighted"):
            params, _ = tune(train, hotpot_ret, hotpot_ann, method, grid(method))
            fold_row["selected"][method] = params
            fold_row["oof_metrics"][method] = evaluate(test, hotpot_ret, hotpot_ann, method, params)
            train_ids = {e["id"] for e in train}
            test_ids = {e["id"] for e in test}
            if train_ids & test_ids:
                raise AssertionError("Fold train/test overlap")
        folds.append(fold_row)

    stability = {}
    for method in ("two_hop_combined", "seed_weighted"):
        metric_names = ("R@2", "R@5", "FS@2", "NDCG@5")
        stability[method] = {
            name: {
                "mean": float(np.mean([fold["oof_metrics"][method][name] for fold in folds])),
                "std": float(np.std([fold["oof_metrics"][method][name] for fold in folds], ddof=1)),
            }
            for name in metric_names
        }
        stability[method]["locked_global_seed2_beta015"] = evaluate(
            full, hotpot_ret, hotpot_ann, method,
            {"seed_k": 2, "beta": 0.150, "w2": 0.25} if method == "seed_weighted" else {"seed_k": 2, "beta": 0.150}
        )

    sensitivity = {}
    hotpot_splits, hotpot_ret, hotpot_ann = split_data("hotpotqa")
    wiki_splits, wiki_ret, wiki_ann = split_data("2wiki")
    for label, examples, retrieval, annotations in (
        ("hotpotqa_heldout_500", hotpot_splits["heldout_500"], hotpot_ret, hotpot_ann),
        ("2wiki_dev_500", wiki_splits["dev_500"], wiki_ret, wiki_ann),
    ):
        points = []
        for seed_k in (1, 2, 3):
            for beta in (i / 100 for i in range(31)):
                row = evaluate(examples, retrieval, annotations, "two_hop_combined",
                               {"seed_k": seed_k, "beta": beta})
                points.append({"seed_k": seed_k, "beta": beta, "R@2": row["R@2"]})
        peak = max(point["R@2"] for point in points)
        sensitivity[label] = {
            "peak_R@2": peak,
            "grid_points": points,
            "within_0_5pp": sum(point["R@2"] >= peak - 0.005 for point in points),
        }

    output = {
        "reverse_transfer": reverse,
        "reverse_transfer_params": reverse_params,
        "five_fold": folds,
        "five_fold_stability": stability,
        "hyperparameter_sensitivity": sensitivity,
    }
    (ROOT / "results/transfer_and_stability.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md = ["# Transfer and Stability", "",
          "## Reverse transfer",
          "| Method | Tuned 2Wiki R@2 | Hotpot heldout R@2 | Hotpot full R@2 |",
          "|---|---:|---:|---:|"]
    for method, row in reverse.items():
        md.append(f"| {method} | {row['tuned_on_2wiki']['R@2']:.4f} | {row['heldout_500']['R@2']:.4f} | {row['full_1000']['R@2']:.4f} |")
    md += ["", "## 5-fold stability",
           "| Method | R@2 mean±std | R@5 mean±std | FS@2 mean±std | NDCG@5 mean±std |",
           "|---|---:|---:|---:|---:|"]
    for method, row in stability.items():
        md.append(f"| {method} | {row['R@2']['mean']:.4f}±{row['R@2']['std']:.4f} "
                  f"| {row['R@5']['mean']:.4f}±{row['R@5']['std']:.4f} "
                  f"| {row['FS@2']['mean']:.4f}±{row['FS@2']['std']:.4f} "
                  f"| {row['NDCG@5']['mean']:.4f}±{row['NDCG@5']['std']:.4f} |")
    (ROOT / "results/transfer_and_stability.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    tex = ["\\begin{table}[t]", "\\centering", "\\caption{Reverse transfer and 5-fold stability.}",
           "\\begin{tabular}{lrrrr}", "\\toprule",
           "Method & Tuned 2Wiki R@2 & Hotpot heldout R@2 & Hotpot full R@2 &",
           "\\midrule"]
    for method, row in reverse.items():
        tex.append(f"{method} & {row['tuned_on_2wiki']['R@2']:.4f} & {row['heldout_500']['R@2']:.4f} & {row['full_1000']['R@2']:.4f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (ROOT / "results/transfer_and_stability.tex").write_text("\n".join(tex), encoding="utf-8")
    print("Wrote reverse-transfer and stability outputs.")
    print("Hyperparameters selected on 2Wiki:")
    print(json.dumps(reverse_params, indent=2, sort_keys=True))
    print("Per-fold 5-fold hyperparameters:")
    print(json.dumps(
        {str(fold["fold"]): fold["selected"] for fold in folds},
        indent=2,
        sort_keys=True,
    ))


if __name__ == "__main__":
    main()
