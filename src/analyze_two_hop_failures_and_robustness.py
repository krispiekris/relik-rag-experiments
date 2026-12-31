"""Failure taxonomy, structural stratification, and linker-noise diagnostics."""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_graph_and_weighted_baselines import (  # noqa: E402
    LOCKED_BETA,
    SEED_K,
    combined_ranking,
    load_split,
    norm,
    one_hop_ranking,
    recall_at_k,
    title_only_ranking,
)


def load_json(path: Path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def hotpot_full():
    examples = load_json(ROOT / "data/hotpotqa_validation_1000.json")["examples"]
    retrieval = {row["id"]: row for row in load_json(ROOT / "results/retrieval_1000.json")["results"]}
    annotations = load_json(ROOT / "data/relik_annotations_1000.json")
    return examples, retrieval, annotations


def wlt(examples: list[dict], baseline_map: dict, method_map: dict, k: int) -> tuple:
    wins = losses = ties = 0
    for example in examples:
        qid = example["id"]
        gold = set(sorted(example["gold_titles"]))
        bge = recall_at_k(baseline_map[qid], gold, k)
        value = recall_at_k(method_map[qid], gold, k)
        if value > bge:
            wins += 1
        elif value < bge:
            losses += 1
        else:
            ties += 1
    return wins, losses, ties


def metrics(examples: list[dict], ranking_maps: dict[str, dict[str, list[str]]]) -> dict:
    report = {}
    bge_map = ranking_maps["bge"]
    for method, ranking_map in ranking_maps.items():
        row = {}
        for k in (2, 5):
            recalls = [
                recall_at_k(ranking_map[e["id"]], set(e["gold_titles"]), k)
                for e in examples
            ]
            row[f"recall@{k}"] = sum(recalls) / len(examples)
            bge_recalls = [
                recall_at_k(bge_map[e["id"]], set(e["gold_titles"]), k)
                for e in examples
            ]
            row[f"delta@{k}"] = row[f"recall@{k}"] - sum(bge_recalls) / len(examples)
            if k == 2:
                row["wins_losses_ties"] = list(wlt(examples, bge_map, ranking_map, k))
        report[method] = row
    return report


def structural_stratum(example: dict, annotation: dict) -> str:
    gold = {norm(title) for title in example["gold_titles"]}
    doc_entities = annotation["document_entities"]
    direct = any(
        norm(gold_title) in {norm(entity) for entity in doc_entities.get(gold_title_raw, [])}
        for gold_title_raw in example["gold_titles"]
        for gold_title in [gold_title_raw]
        if norm(gold_title) in gold
    )
    if not direct:
        for left_raw in example["gold_titles"]:
            left_norm = norm(left_raw)
            for right_raw in example["gold_titles"]:
                if left_raw != right_raw:
                    linked = {norm(entity) for entity in doc_entities.get(left_raw, [])}
                    if norm(right_raw) in linked:
                        direct = True
                        break
            if direct:
                break
    if direct:
        return "direct_gold_bridge"
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    if gold & query_entities:
        return "query_title_parallel"
    return "unlinked_gold_pair"


def ranking_maps(examples: list[dict], retrieval: dict, annotations: dict) -> dict:
    maps = {
        "bge": {},
        "one_hop_body": {},
        "one_hop_title": {},
        "two_hop_combined": {},
    }
    for example in examples:
        qid = example["id"]
        maps["bge"][qid] = retrieval[qid]["semantic_ranking"]
        maps["one_hop_body"][qid] = one_hop_ranking(retrieval[qid], annotations[qid])
        maps["one_hop_title"][qid] = title_only_ranking(retrieval[qid], annotations[qid])
        maps["two_hop_combined"][qid] = combined_ranking(retrieval[qid], annotations[qid])
    return maps


def seed_oracle_ranking(example: dict, retrieval: dict, annotation: dict) -> list[str]:
    ranking = retrieval["semantic_ranking"]
    gold = {norm(title) for title in example["gold_titles"]}
    seed_guaranteed = list(ranking[:SEED_K])
    if not any(norm(title) in gold for title in seed_guaranteed):
        highest_gold = next((title for title in ranking if norm(title) in gold), None)
        if highest_gold is not None:
            seed_guaranteed = [highest_gold] + seed_guaranteed[1:]
    oracle_retrieval = dict(retrieval)
    oracle_retrieval["semantic_ranking"] = seed_guaranteed + [
        title for title in ranking if title not in seed_guaranteed
    ]
    return combined_ranking(oracle_retrieval, annotation)


def taxonomy(examples: list[dict], retrieval: dict, annotations: dict) -> dict:
    counts = defaultdict(int)
    records = defaultdict(list)
    oracle_metrics = {2: 0.0, 5: 0.0}
    for example in examples:
        qid = example["id"]
        ret = retrieval[qid]
        ann = annotations[qid]
        ranking = ret["semantic_ranking"]
        combined = combined_ranking(ret, ann)
        gold = set(example["gold_titles"])
        oracle = seed_oracle_ranking(example, ret, ann)
        oracle_metrics[2] += recall_at_k(oracle, gold, 2)
        oracle_metrics[5] += recall_at_k(oracle, gold, 5)
        bge_r2 = recall_at_k(ranking, gold, 2)
        combined_r2 = recall_at_k(combined, gold, 2)
        if combined_r2 >= bge_r2:
            continue

        seed_titles = ranking[:SEED_K]
        gold_in_seeds = {title for title in gold if title in seed_titles}
        if len(gold_in_seeds) == 0:
            bucket = "seed_missed_hop1_gold"
        else:
            seed_entities = {
                norm(entity)
                for title in seed_titles
                for entity in ann["document_entities"].get(title, [])
            }
            missing_gold = sorted(title for title in gold if title not in seed_titles)
            missing_gold = missing_gold or [sorted(gold)[0]]
            query_entities = {norm(entity) for entity in ann["query_entities"]}
            missing_link = any(
                norm(title) not in seed_entities and norm(title) not in query_entities
                for title in missing_gold
            )
            if missing_link:
                bucket = "missing_gold_bridge_link"
            else:
                boosted_missing = []
                for title in missing_gold:
                    title_norm = norm(title)
                    if title_norm in query_entities:
                        boosted_missing.append(title)
                    else:
                        bridge = seed_entities
                        if title_norm in bridge:
                            boosted_missing.append(title)
                bge_positions = {title: ranking.index(title) for title in ranking if title in gold}
                boosted_distractors = [
                    title for title in combined[:2]
                    if title not in gold
                    and (norm(title) in seed_entities
                         or norm(title) in query_entities)
                ]
                if not boosted_missing or boosted_distractors:
                    bucket = "distractor_bridge_displacement"
                else:
                    bucket = "insufficient_beta_margin"

        counts[bucket] += 1
        records[bucket].append(qid)


    for k in (2, 5):
        oracle_metrics[k] /= len(examples)
    return {
        "counts": dict(sorted(counts.items())),
        "records": dict(sorted(records.items())),
        "loss_count": sum(counts.values()),
        "seed_set_oracle_recall": oracle_metrics,
    }


def full_imperfect_taxonomy(examples: list[dict], retrieval: dict, annotations: dict) -> dict:
    counts = defaultdict(int)
    records = defaultdict(list)
    for example in examples:
        qid = example["id"]
        ann = annotations[qid]
        gold = {norm(title) for title in example["gold_titles"]}
        bge = retrieval[qid]["semantic_ranking"]
        combined = combined_ranking(retrieval[qid], ann)
        if recall_at_k(combined, set(example["gold_titles"]), 2) >= 1.0:
            continue
        seed_titles = bge[:SEED_K]
        seed_norm = {norm(title) for title in seed_titles}
        seed_entities = {
            norm(entity)
            for title in seed_titles
            for entity in ann["document_entities"].get(title, [])
        }
        query_entities = {norm(entity) for entity in ann["query_entities"]}
        gold_missing_seed = any(title in gold and title not in seed_norm for title in gold)
        if gold_missing_seed and not any(title in seed_norm for title in gold):
            bucket = "seed_missed_hop1_gold"
        elif any(title not in seed_entities and title not in query_entities for title in gold):
            bucket = "missing_gold_bridge_link"
        elif any(
            norm(title) in seed_entities or norm(title) in query_entities
            for title in combined[:2] if norm(title) not in gold
        ):
            bucket = "distractor_bridge_displacement"
        else:
            bucket = "insufficient_beta_margin"
        counts[bucket] += 1
        records[bucket].append(qid)
    return {
        "counts": dict(sorted(counts.items())),
        "records": dict(sorted(records.items())),
        "imperfect_count": sum(counts.values()),
    }


def dropout_entities(annotation: dict, probability: float, rng: random.Random) -> dict:
    result = {
        "query_entities": [
            entity for entity in annotation["query_entities"]
            if rng.random() >= probability
        ],
        "document_entities": {},
    }
    for title, entities in annotation["document_entities"].items():
        result["document_entities"][title] = [
            entity for entity in entities if rng.random() >= probability
        ]
    return result


def inject_entities(annotation: dict, vocabulary: list[str], probability: float,
                    rng: random.Random) -> dict:
    result = {
        "query_entities": list(annotation["query_entities"]),
        "document_entities": {
            title: list(entities)
            for title, entities in annotation["document_entities"].items()
        },
    }
    if probability <= 0:
        return result
    for title in result["document_entities"]:
        count = max(1, int(round(probability * len(result["document_entities"][title]))))
        count = min(count, len(vocabulary))
        result["document_entities"][title].extend(
            rng.sample(vocabulary, k=count)
        )
    count = max(1, int(round(probability * len(result["query_entities"]))))
    count = min(count, len(vocabulary))
    result["query_entities"].extend(rng.sample(vocabulary, k=count))
    return result


def noisy_ranking(retrieval: dict, noisy_annotation: dict) -> list[str]:
    return combined_ranking(retrieval, noisy_annotation)


def noise_sweep(examples: list[dict], retrieval: dict, annotations: dict) -> dict:
    vocabulary = sorted({
        norm(entity)
        for ann in annotations.values()
        for entities in ann["document_entities"].values()
        for entity in entities
    })
    probabilities = (0.0, 0.10, 0.20, 0.30, 0.50)
    output = {}
    for mode in ("dropout", "injection"):
        output[mode] = {}
        for probability in probabilities:
            r2_values = []
            r5_values = []
            for seed in range(5):
                rng = random.Random(seed)
                r2 = r5 = 0.0
                for example in examples:
                    qid = example["id"]
                    ann = annotations[qid]
                    if mode == "dropout":
                        noisy = dropout_entities(ann, probability, rng)
                    else:
                        noisy = inject_entities(ann, vocabulary, probability, rng)
                    ranking = noisy_ranking(retrieval[qid], noisy)
                    gold = set(example["gold_titles"])
                    r2 += recall_at_k(ranking, gold, 2)
                    r5 += recall_at_k(ranking, gold, 5)
                r2_values.append(r2 / len(examples))
                r5_values.append(r5 / len(examples))
            bge_r2 = sum(
                recall_at_k(retrieval[e["id"]]["semantic_ranking"], set(e["gold_titles"]), 2)
                for e in examples
            ) / len(examples)
            bge_r5 = sum(
                recall_at_k(retrieval[e["id"]]["semantic_ranking"], set(e["gold_titles"]), 5)
                for e in examples
            ) / len(examples)
            output[mode][str(probability)] = {
                "r2_mean": float(np.mean(r2_values)),
                "r2_std": float(np.std(r2_values, ddof=0)),
                "r5_mean": float(np.mean(r5_values)),
                "r5_std": float(np.std(r5_values, ddof=0)),
                "delta_r2_vs_bge": float(np.mean(r2_values) - bge_r2),
                "delta_r5_vs_bge": float(np.mean(r5_values) - bge_r5),
            }
    return output


def structural_report(examples: list[dict], retrieval: dict, annotations: dict) -> dict:
    strata = defaultdict(list)
    for example in examples:
        strata[structural_stratum(example, annotations[example["id"]])].append(example)
    report = {}
    for name, subset in strata.items():
        maps = ranking_maps(subset, retrieval, annotations)
        row = metrics(subset, maps)
        row["count"] = len(subset)
        row["share"] = len(subset) / len(examples)
        report[name] = row
    return report


def case_studies(examples: list[dict], retrieval: dict, annotations: dict,
                 loss_analysis: dict, dataset_name: str) -> list[dict]:
    maps = ranking_maps(examples, retrieval, annotations)
    cases = []
    clean_win = None
    for example in examples:
        qid = example["id"]
        gold = set(example["gold_titles"])
        bge = maps["bge"][qid]
        one = maps["one_hop_body"][qid]
        two = maps["two_hop_combined"][qid]
        if recall_at_k(bge, gold, 2) < 1.0 and recall_at_k(one, gold, 2) <= recall_at_k(bge, gold, 2):
            if recall_at_k(two, gold, 2) > recall_at_k(bge, gold, 2):
                clean_win = example
                break
    if clean_win:
        qid = clean_win["id"]
        promoted = [
            title for title in maps["two_hop_combined"][qid][:2]
            if norm(title) in {norm(g) for g in clean_win["gold_titles"]}
            and title not in maps["bge"][qid][:2]
        ]
        promoted_title = promoted[0] if promoted else None
        seed_entities = {
            norm(entity)
            for title in retrieval[qid]["semantic_ranking"][:SEED_K]
            for entity in annotations[qid]["document_entities"].get(title, [])
        }
        promoted_norm = norm(promoted_title) if promoted_title else ""
        triggering = promoted_norm if promoted_norm in seed_entities else None
        if triggering is None:
            triggering = next((entity for entity in sorted(seed_entities)
                               if entity == promoted_norm), None)
        cases.append({
            "kind": "clean_2hop_win",
            "question": clean_win["question"],
            "gold_titles": clean_win["gold_titles"],
            "bge_top2": retrieval[qid]["semantic_ranking"][:2],
            "two_hop_top2": maps["two_hop_combined"][qid][:2],
            "triggering_entity": triggering,
            "bucket_label": "two_hop_rescue",
        })

    loss_ids = set()
    for _, dataset in loss_analysis.get("datasets", {}).items():
        loss_ids.update(query["id"] for query in dataset.get("loss_queries", []))
    rescued_loss = next(
        (
            example for example in examples
            if example["id"] in loss_ids
            and recall_at_k(maps["two_hop_combined"][example["id"]], set(example["gold_titles"]), 2)
            >= recall_at_k(maps["bge"][example["id"]], set(example["gold_titles"]), 2)
        ),
        None,
    )
    if rescued_loss:
        qid = rescued_loss["id"]
        cases.append({
            "kind": "rescued_1hop_loss",
            "question": rescued_loss["question"],
            "gold_titles": rescued_loss["gold_titles"],
            "bge_top2": retrieval[qid]["semantic_ranking"][:2],
            "two_hop_top2": maps["two_hop_combined"][qid][:2],
            "triggering_entity": None,
            "bucket_label": "rescued_multi_entity_loss",
        })

    failure = None
    for example in examples:
        qid = example["id"]
        gold = set(example["gold_titles"])
        if recall_at_k(maps["two_hop_combined"][qid], gold, 2) < recall_at_k(maps["bge"][qid], gold, 2):
            failure = example
            break
    if failure:
        qid = failure["id"]
        seeds = retrieval[qid]["semantic_ranking"][:SEED_K]
        seed_entities = {
            norm(entity)
            for title in seeds
            for entity in annotations[qid]["document_entities"].get(title, [])
        }
        top2 = maps["two_hop_combined"][qid][:2]
        distractors = [title for title in top2 if title not in set(failure["gold_titles"])]
        displacing = distractors[0] if distractors else None
        displacing_norm = norm(displacing) if displacing else ""
        triggering = displacing_norm if displacing_norm in seed_entities else next(
            (entity for entity in sorted(seed_entities) if entity == displacing_norm), None
        )
        cases.append({
            "kind": "representative_2hop_failure",
            "question": failure["question"],
            "gold_titles": failure["gold_titles"],
            "bge_top2": retrieval[qid]["semantic_ranking"][:2],
            "two_hop_top2": top2,
            "triggering_entity": triggering,
            "distractor_title": distractors[0] if distractors else None,
            "bucket_label": "distractor_bridge_displacement",
        })
    return cases


def md_table(title: str, report: dict) -> str:
    lines = [f"### {title}", "| Stratum | Count | Share | BGE R@2 | 1-hop R@2 | 2-hop R@2 | Delta R@2 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in report.items():
        lines.append(
            f"| {name} | {row['count']} | {row['share']:.2%} "
            f"| {row['bge']['recall@2']:.4f} "
            f"| {row['one_hop_body']['recall@2']:.4f} "
            f"| {row['two_hop_combined']['recall@2']:.4f} "
            f"| {row['two_hop_combined']['delta@2']:+.4f} |"
        )
    return "\n".join(lines)


def tex_table(title: str, report: dict) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{" + title + "}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Stratum & Count & Share & BGE R@2 & 1-hop R@2 & 2-hop R@2 & $\\Delta$ R@2 \\\\",
        "\\midrule",
    ]
    for name, row in report.items():
        lines.append(
            f"{name} & {row['count']} & {row['share']:.2%} "
            f"& {row['bge']['recall@2']:.4f} "
            f"& {row['one_hop_body']['recall@2']:.4f} "
            f"& {row['two_hop_combined']['recall@2']:.4f} "
            f"& {row['two_hop_combined']['delta@2']:+.4f} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    hotpot_full_examples, hotpot_full_retrieval, hotpot_full_annotations = hotpot_full()
    wiki_examples, wiki_retrieval, wiki_annotations = load_split("2wiki", "dev_500")

    split_specs = [
        ("hotpotqa_val_500", *load_split("hotpotqa", "val_500")),
        ("hotpotqa_heldout_500", *load_split("hotpotqa", "heldout_500")),
        ("hotpotqa_full_1000", hotpot_full_examples, hotpot_full_retrieval, hotpot_full_annotations),
        ("2wiki_dev_500", wiki_examples, wiki_retrieval, wiki_annotations),
    ]

    loss_analysis = load_json(ROOT / "results/multi_entity_r2_loss_analysis.json") if (
        ROOT / "results/multi_entity_r2_loss_analysis.json"
    ).exists() else {"datasets": {}}

    output = {"taxonomies": {}, "structural_stratification": {}, "linker_noise": {}, "case_studies": {}}
    md = "# Two-Hop Failure Diagnostics\n\n"
    tex_parts = []

    for name, examples, retrieval, annotations in split_specs:
        maps = ranking_maps(examples, retrieval, annotations)
        if name in ("hotpotqa_full_1000", "2wiki_dev_500"):
            tax = taxonomy(examples, retrieval, annotations)
            if name == "hotpotqa_full_1000" and tax["loss_count"] != 59:
                raise AssertionError(f"Hotpot full loss partition count={tax['loss_count']}, expected 59")
            if name == "2wiki_dev_500" and tax["loss_count"] != 19:
                raise AssertionError(f"2Wiki loss partition count={tax['loss_count']}, expected 19")
            output["taxonomies"][name] = tax
            tax["full_imperfect_taxonomy"] = full_imperfect_taxonomy(examples, retrieval, annotations)
        structural = structural_report(examples, retrieval, annotations)
        output["structural_stratification"][name] = structural
        md += f"## {name}\n\n" + md_table("Structural Stratification", structural) + "\n\n"
        tex_parts.append(tex_table(name + " Structural Stratification", structural))
        if name in ("hotpotqa_val_500", "hotpotqa_heldout_500", "hotpotqa_full_1000",
                    "2wiki_dev_500"):
            output["linker_noise"][name] = noise_sweep(examples, retrieval, annotations)

    output["case_studies"]["hotpotqa_heldout_500"] = case_studies(
        *load_split("hotpotqa", "heldout_500"), loss_analysis, "hotpotqa"
    )
    output["case_studies"]["2wiki_dev_500"] = case_studies(
        wiki_examples, wiki_retrieval, wiki_annotations, loss_analysis, "2wiki"
    )

    md += "## Failure Taxonomies\n\n"
    md += "| Split | Bucket | Count |\n|---|---|---:|\n"
    for name, tax in output["taxonomies"].items():
        for bucket, count in tax["counts"].items():
            md += f"| {name} | {bucket} | {count} |\n"
        md += f"| {name} | **loss_count** | **{tax['loss_count']}** |\n"

    md += "\n## Qualitative Case Studies\n\n"
    for dataset_name, cases in output["case_studies"].items():
        md += f"### {dataset_name}\n"
        for case in cases:
            md += f"- **{case['kind']}**: {case['question']}  \n"
            md += f"  - Gold: {', '.join(case['gold_titles'])}  \n"
            md += f"  - BGE top-2: {', '.join(case['bge_top2'])}  \n"
            md += f"  - 2-hop top-2: {', '.join(case['two_hop_top2'])}  \n"
            md += f"  - Entity: {case.get('triggering_entity')} | Bucket: {case['bucket_label']}  \n"

    json_path = ROOT / "results/two_hop_diagnostics.json"
    json_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path = ROOT / "results/two_hop_diagnostics.md"
    md_path.write_text(md + "\n", encoding="utf-8")
    tex_path = ROOT / "results/two_hop_diagnostics_tables.tex"
    tex_path.write_text("\n".join(tex_parts), encoding="utf-8")

    print(md)
    print(f"Saved: {json_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
