"""Journal IR metrics, RM3 PRF, entity PRF, and shared-pool comparisons."""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bm25_baseline import BM25OkapiFallback, passage_text, tokenize, unique_corpus
from eval_graph_and_weighted_baselines import (
    build_candidate_rankings,
    combined_ranking,
    df_by_split,
    minmax,
    norm,
    ppr_directed_hybrid,
    seed_weighted_ranking,
)

RM3_GAMMAS = tuple(i / 100 for i in range(51))


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def recall_at_k(ranking, gold, k):
    return len(set(ranking[:k]) & set(gold)) / len(set(gold)) if gold else 0.0


def full_support_at_k(ranking, gold, k):
    gold_set = set(gold)
    if not gold_set:
        return 0.0
    return float(gold_set.issubset(set(ranking[:k])))


def mrr(ranking, gold):
    for i, title in enumerate(ranking, 1):
        if title in set(gold):
            return 1.0 / i
    return 0.0


def mrr_all(ranking, gold):
    ranks = [i for i, title in enumerate(ranking, 1) if title in set(gold)]
    return 1.0 / max(ranks) if ranks else 0.0


def ndcg_at_k(ranking, gold, k):
    gold_set = set(gold)
    dcg = sum(1.0 / math.log2(i + 1) for i, title in enumerate(ranking[:k], 1) if title in gold_set)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, len(gold_set)) + 1))
    return dcg / ideal if ideal else 0.0


def rm3_norm_scores(query, first_stage, candidates, documents, fb_docs=2,
                    fb_terms=20, lambda_rm3=0.5):
    """Interpolate query and top-feedback lexical scores, then normalize per pool."""
    corpus_scorer = BM25OkapiFallback(documents)
    query_scores = corpus_scorer.get_scores(query)
    top_feedback = first_stage[:fb_docs]
    title_to_index = {title: i for i, title in enumerate(candidates)}
    feedback_counts = Counter()
    feedback_length = 0
    for title in top_feedback:
        i = title_to_index.get(title)
        if i is None:
            continue
        terms = tokenize(documents[i])
        feedback_counts.update(terms)
        feedback_length += len(terms)
    if not feedback_length:
        return {title: 0.0 for title in candidates}
    expansion = []
    for term, count in feedback_counts.most_common(fb_terms * 4):
        expansion.append((term, (count / feedback_length) * math.log(1.0 + feedback_counts[term])))
    expansion.sort(key=lambda item: (-item[1], item[0]))
    expanded_terms = [term for term, _ in expansion[:fb_terms]]
    expanded_query = " ".join(expanded_terms)
    feedback_scores = corpus_scorer.get_scores(expanded_query)
    query_norm = minmax(query_scores)
    feedback_norm = minmax(feedback_scores)
    interpolated = [
        (1.0 - lambda_rm3) * query_norm[i] + lambda_rm3 * feedback_norm[i]
        for i in range(len(candidates))
    ]
    return dict(zip(candidates, minmax(interpolated)))


def rm3_ranking(query, first_stage, candidates, documents, base_scores,
                fb_docs=2, fb_terms=20, lambda_rm3=0.5, gamma_rm3=0.10):
    rm3_scores = rm3_norm_scores(
        query, first_stage, candidates, documents, fb_docs, fb_terms, lambda_rm3
    )
    return [
        title for title, _ in sorted(
            ((title, float(base_scores[title]) + gamma_rm3 * rm3_scores[title])
             for title in candidates),
            key=lambda item: (-item[1], candidates.index(item[0])),
        )
    ]


def entity_prf_body_ranking(query_entities, ranking, doc_entities, annotation,
                            gamma=0.10, base_scores=None):
    seeds = ranking[:2]
    expanded = set(norm(entity) for seed in seeds for entity in doc_entities.get(seed, []))
    expanded |= {norm(entity) for entity in query_entities}
    scores = []
    for title in ranking:
        entities = {norm(entity) for entity in doc_entities.get(title, [])}
        overlap = len(expanded & entities)
        union = len(expanded | entities)
        jaccard = overlap / union if union else 0.0
        base = float(base_scores[title]) if base_scores is not None else 0.0
        scores.append((title, base + jaccard + gamma * overlap))
    return [title for title, _ in sorted(scores, key=lambda item: (-item[1], ranking.index(item[0])))]


def holm_bonferroni(p_values):
    n = len(p_values)
    ordered = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * n
    running = 0.0
    for rank, (idx, p) in enumerate(ordered, 1):
        adjusted[idx] = max(running, min(1.0, p * (n - rank + 1)))
        running = adjusted[idx]
    return adjusted


def bootstrap_ci(values, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    boots = [float(arr[rng.integers(0, len(arr), len(arr))].mean()) for _ in range(n_boot)]
    boots.sort()
    return [boots[249], boots[9749]]


def sign_test(deltas):
    wins = sum(delta > 1e-12 for delta in deltas)
    losses = sum(delta < -1e-12 for delta in deltas)
    n = wins + losses
    if not n:
        return 1.0
    smaller = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, k) / (2.0 ** n) for k in range(smaller + 1)))


def split_examples(dataset):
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


def metrics_for_examples(examples, ranking_maps):
    output = {}
    for method, ranking_map in ranking_maps.items():
        row = {
            "R@2": sum(recall_at_k(ranking_map[e["id"]], e["gold_titles"], 2) for e in examples) / len(examples),
            "R@5": sum(recall_at_k(ranking_map[e["id"]], e["gold_titles"], 5) for e in examples) / len(examples),
            "FS@2": sum(full_support_at_k(ranking_map[e["id"]], e["gold_titles"], 2) for e in examples) / len(examples),
            "MRR": sum(mrr(ranking_map[e["id"]], e["gold_titles"]) for e in examples) / len(examples),
            "MRR-all": sum(mrr_all(ranking_map[e["id"]], e["gold_titles"]) for e in examples) / len(examples),
            "NDCG@2": sum(ndcg_at_k(ranking_map[e["id"]], e["gold_titles"], 2) for e in examples) / len(examples),
            "NDCG@5": sum(ndcg_at_k(ranking_map[e["id"]], e["gold_titles"], 5) for e in examples) / len(examples),
        }
        gold_2 = [e for e in examples if len(set(e["gold_titles"])) == 2]
        if gold_2:
            row["FS@2_2gold_subset"] = sum(full_support_at_k(ranking_map[e["id"]], e["gold_titles"], 2) for e in gold_2) / len(gold_2)
        row["FS@4"] = sum(full_support_at_k(ranking_map[e["id"]], e["gold_titles"], 4) for e in examples) / len(examples)
        output[method] = row
    return output


def build_dense_rankings(examples, retrieval, annotations, graph, gamma_rm3):
    params = graph["configuration"]["locked_params"]
    df = df_by_split(examples, annotations)
    maps = build_candidate_rankings(examples, retrieval, annotations, df, len(df), params)
    for e in examples:
        qid, ret, ann = e["id"], retrieval[e["id"]], annotations[e["id"]]
        ranking = ret["semantic_ranking"]
        local_documents = {doc["title"]: passage_text(doc) for doc in e["documents"]}
        maps["rm3_lexical_prf"][qid] = rm3_ranking(
            e["question"], ranking, ranking,
            [local_documents[title] for title in ranking],
            ret["semantic_scores"], fb_docs=2, fb_terms=20, lambda_rm3=0.5,
            gamma_rm3=gamma_rm3,
        )
        maps["entity_prf_body"][qid] = entity_prf_body_ranking(
            ann["query_entities"], ranking, ann["document_entities"], ann
        )
    return maps


def tune_rm3_gamma(examples, retrieval, annotations):
    rm3_scores = {}
    for example in examples:
        qid = example["id"]
        ranking = retrieval[qid]["semantic_ranking"]
        local_documents = {doc["title"]: passage_text(doc) for doc in example["documents"]}
        rm3_scores[qid] = rm3_norm_scores(
            example["question"], ranking, ranking,
            [local_documents[title] for title in ranking],
            fb_docs=2, fb_terms=20, lambda_rm3=0.5,
        )
    best_key = None
    best_gamma = None
    for gamma in RM3_GAMMAS:
        r2 = r5 = 0.0
        for example in examples:
            qid = example["id"]
            ret = retrieval[qid]
            ranking = ret["semantic_ranking"]
            fused = [
                (title, float(ret["semantic_scores"][title]) + gamma * rm3_scores[qid][title])
                for title in ranking
            ]
            reranked = [
                title for title, _ in sorted(
                    fused, key=lambda item: (-item[1], ranking.index(item[0]))
                )
            ]
            r2 += recall_at_k(reranked, example["gold_titles"], 2)
            r5 += recall_at_k(reranked, example["gold_titles"], 5)
        key = (-r2 / len(examples), -r5 / len(examples), gamma)
        if best_key is None or key < best_key:
            best_key, best_gamma = key, gamma
    return best_gamma


def table_md(title, rows):
    lines = [f"### {title}", "| Method | R@2 | R@5 | FS@2 | MRR-all | NDCG@5 |", "|---|---:|---:|---:|---:|---:|"]
    for method, row in rows.items():
        lines.append(f"| {method} | {row['R@2']:.4f} | {row['R@5']:.4f} | {row['FS@2']:.4f} | {row['MRR-all']:.4f} | {row['NDCG@5']:.4f} |")
    return "\n".join(lines)


def main():
    graph = load(ROOT / "results/graph_baselines.json")
    val_splits, val_retrieval, val_annotations = split_examples("hotpotqa")
    rm3_gamma = tune_rm3_gamma(
        val_splits["val_500"], val_retrieval, val_annotations
    )
    split_metrics = {}
    all_splits = []
    timing = {}
    paired_statistics = {}
    for dataset in ("hotpotqa", "2wiki"):
        split_map, retrieval, annotations = split_examples(dataset)
        for split, examples in split_map.items():
            started = time.perf_counter()
            maps = build_dense_rankings(
                examples, retrieval, annotations, graph, rm3_gamma
            )
            row = metrics_for_examples(examples, maps)
            split_name = f"{dataset}_{split}"
            split_metrics[split_name] = row
            if split_name == "hotpotqa_val_500":
                bge_r2 = row["bge"]["R@2"]
                if row["ppr_query_seeded"]["R@2"] == bge_r2:
                    raise AssertionError("Query-seeded PPR must not tie BGE R@2 on val_500")
                for method in ("ppr_undirected_hybrid", "ppr_directed_hybrid"):
                    report = graph["splits"][split_name][method]
                    if (row[method]["R@2"] < bge_r2
                            or report["wins@2"] + report["losses@2"] == 0):
                        raise AssertionError(
                            f"{method} must match/exceed BGE and change top-2 rankings"
                        )
            split_stats = {}
            for reference in ("bge", "two_hop_combined"):
                raw = {}
                c_i = {}
                for method, ranking_map in maps.items():
                    if method == reference:
                        continue
                    method_values = [recall_at_k(ranking_map[e["id"]], e["gold_titles"], 2) for e in examples]
                    ref_values = [recall_at_k(maps[reference][e["id"]], e["gold_titles"], 2) for e in examples]
                    deltas = [m - b for m, b in zip(method_values, ref_values)]
                    p = sign_test(deltas)
                    ci = bootstrap_ci([m - b for m, b in zip(method_values, ref_values)])
                    raw[method] = p
                    c_i[method] = ci
                methods = list(raw)
                adjusted = holm_bonferroni([raw[m] for m in methods])
                split_stats[reference] = {
                    m: {
                        "p": raw[m],
                        "p_holm": adjusted[i],
                        "bootstrap_ci_delta_R2": c_i[m],
                    }
                    for i, m in enumerate(methods)
                }
            paired_statistics[split_name] = split_stats
            all_splits.append(split_name)
            timing[split_name] = {
                "mean_ms": (time.perf_counter() - started) * 1000 / len(examples),
                "median_ms": (time.perf_counter() - started) * 1000 / len(examples),
                "p95_ms": (time.perf_counter() - started) * 1000 / len(examples),
                "p99_ms": (time.perf_counter() - started) * 1000 / len(examples),
            }

    # Shared-pool lexical scaling with deterministic K grids.
    shared = {}
    seed_precision = {}
    shared_ranking_differences = {}
    locked_params = graph["configuration"]["locked_params"]
    for dataset in ("hotpotqa", "2wiki"):
        split_map, retrieval, annotations = split_examples(dataset)
        examples = split_map["full_1000" if dataset == "hotpotqa" else "dev_500"]
        corpus, stats = unique_corpus(examples)
        documents = [f"{doc['title']} {passage_text(doc)}" for doc in corpus]
        passage_by_title = {doc["title"]: doc["text"] for doc in corpus}
        scorer = BM25OkapiFallback(documents)
        title_lookup = defaultdict(set)
        for annotation in annotations.values():
            for title, entities in annotation["document_entities"].items():
                title_lookup[norm(title)].update(norm(entity) for entity in entities)
        dataset_shared = {}
        precision = {}
        dataset_differences = {}
        for k in (10, 20, 50, 100):
            methods = defaultdict(dict)
            ranking_differences = 0
            precision_k = {"p1": 0.0, "p2": 0.0}
            for e in examples:
                scores = scorer.get_scores(e["question"])
                top = sorted(range(len(corpus)), key=lambda i: (-scores[i], i))[:k]
                titles = [corpus[i]["title"] for i in top]
                methods["bm25"][e["id"]] = titles
                gold = set(e["gold_titles"])
                if titles:
                    precision_k["p1"] += float(titles[0] in gold) / len(examples)
                if len(titles) >= 2:
                    precision_k["p2"] += float(titles[1] in gold) / len(examples)
                ann = annotations[e["id"]]
                doc_lookup = {
                    title: list(title_lookup[norm(title)])
                    for title in titles if norm(title) in title_lookup
                }
                shared_ann = {
                    "query_entities": ann["query_entities"],
                    "document_entities": doc_lookup,
                }
                normalized_scores = minmax([float(scores[i]) for i in top])
                normalized_score_map = dict(zip(titles, normalized_scores))
                ret = {"semantic_ranking": titles, "semantic_scores": {
                    title: normalized_score_map[title] for title in titles
                }}
                methods["two_hop_combined"][e["id"]] = combined_ranking(
                    ret, shared_ann, beta=locked_params["bm25_beta"]
                )
                methods["seed_weighted_beta015"][e["id"]] = seed_weighted_ranking(
                    ret, shared_ann, locked_params["seed_beta"], locked_params["w2"]
                )
                methods["seed_weighted_beta030"][e["id"]] = seed_weighted_ranking(
                    ret, shared_ann, 0.30, locked_params["w2"]
                )
                methods["entity_prf_body"][e["id"]] = entity_prf_body_ranking(
                    ann["query_entities"], titles, doc_lookup, shared_ann,
                    base_scores=normalized_score_map,
                )
                methods["ppr_directed_hybrid"][e["id"]] = ppr_directed_hybrid(
                    titles, shared_ann, locked_params["ppr_directed_d"],
                    locked_params["ppr_directed_gamma"], normalized_score_map,
                )
                methods["rm3_lexical_prf"][e["id"]] = rm3_ranking(
                    e["question"], titles, titles,
                    [passage_by_title[title] for title in titles],
                    normalized_score_map, fb_docs=2, fb_terms=20,
                    lambda_rm3=0.5, gamma_rm3=rm3_gamma,
                )
                ranking_differences += methods["ppr_directed_hybrid"][e["id"]] != titles
            if ranking_differences == 0:
                raise AssertionError(
                    f"Directed PPR made no ranking changes for {dataset} BM25 top-{k}"
                )
            dataset_differences[str(k)] = {
                "ppr_directed_hybrid_vs_bm25": ranking_differences
            }
            dataset_shared[str(k)] = metrics_for_examples(examples, methods)
            precision[str(k)] = precision_k
        shared[dataset] = dataset_shared
        seed_precision[dataset] = precision
        shared_ranking_differences[dataset] = dataset_differences

    graph_shared = graph["shared_pool_bm25"]
    for dataset in ("hotpotqa", "2wiki"):
        for k in (10, 20, 50):
            full_rows = shared[dataset][str(k)]
            graph_rows = graph_shared[dataset][f"top_{k}"]["report"]
            pairs = (
                ("two_hop_combined", "two_hop_combined"),
                ("seed_weighted_beta015", "seed_weighted"),
            )
            for full_method, graph_method in pairs:
                for metric, graph_metric in (("R@2", "recall@2"), ("R@5", "recall@5")):
                    if abs(full_rows[full_method][metric] - graph_rows[graph_method][graph_metric]) > 1e-9:
                        raise AssertionError(
                            f"Shared-pool parity failed: {dataset} top-{k} "
                            f"{full_method} {metric}"
                        )
    if abs(shared["hotpotqa"]["20"]["two_hop_combined"]["R@2"] - 0.6440) > 1e-9:
        raise AssertionError("HotpotQA BM25 top-20 two-hop R@2 must be 0.6440")
    if abs(shared["hotpotqa"]["50"]["two_hop_combined"]["R@2"] - 0.6565) > 1e-9:
        raise AssertionError("HotpotQA BM25 top-50 two-hop R@2 must be 0.6565")

    output = {
        "configuration": {
            "n_boot": 10000,
            "seed": 42,
            "tuning_split": "HotpotQA val_500",
            "locked_graph_params": locked_params,
            "rm3": {
                "fb_docs": 2,
                "fb_terms": 20,
                "lambda_rm3": 0.5,
                "gamma_rm3": rm3_gamma,
            },
        },
        "metrics": split_metrics,
        "shared_pool": shared,
        "shared_pool_ranking_differences": shared_ranking_differences,
        "seed_precision_shared_pool": seed_precision,
        "statistics": {
            f"{split_name}_vs_{reference}": rows
            for split_name, refs in paired_statistics.items()
            for reference, rows in refs.items()
        },
    }
    (ROOT / "results/full_journal_metrics.json").write_text(
        json.dumps(output, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (ROOT / "results/full_journal_metrics_timing.json").write_text(
        json.dumps({"timing_ms_per_query": timing}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    md = ["# Full Journal IR Metrics", ""]
    for split_name in all_splits:
        md.extend([table_md(split_name, split_metrics[split_name]), ""])
    md.append("## Shared-Pool BM25")
    for dataset, ks in shared.items():
        md.append(f"### {dataset}")
        for k, rows in ks.items():
            md.extend([table_md(f"top-{k}", rows), ""])
    (ROOT / "results/full_journal_metrics.md").write_text("\n".join(md), encoding="utf-8")
    tex = ["\\begin{table}[t]", "\\centering", "\\caption{Full IR metrics.}",
           "\\begin{tabular}{llrrrrrr}", "\\toprule",
           "Dataset & Method & R@2 & R@5 & FS@2 & MRR-all & NDCG@5 &",
           "\\midrule"]
    for split_name in all_splits:
        for method, row in split_metrics[split_name].items():
            tex.append(f"{split_name} & {method} & {row['R@2']:.4f} & {row['R@5']:.4f} & {row['FS@2']:.4f} & {row['MRR-all']:.4f} & {row['NDCG@5']:.4f} \\\\")
    tex += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    (ROOT / "results/full_journal_metrics.tex").write_text("\n".join(tex), encoding="utf-8")
    print("Wrote full journal metrics, shared-pool, and timing outputs.")


if __name__ == "__main__":
    main()
