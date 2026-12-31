"""Offline graph, weighted-bridge, calibration, and PPR baselines."""

from __future__ import annotations

import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bm25_baseline import (  # noqa: E402
    BM25OkapiFallback,
    tokenize,
    unique_corpus,
)

SEED_K = 2
LOCKED_BETA = 0.150
TOP_KS = (2, 5)
PPR_DAMPINGS = (0.50, 0.70, 0.85)
PPR_GAMMAS = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30)
IDF_BETAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
SEED_WEIGHTS = (0.0, 0.15, 0.25, 0.40, 0.50, 0.75)
DISTRACTOR_BETAS = (0.10, 0.15, 0.20)
BETA_3_VALUES = (0.05, 0.10, 0.15)
CALIBRATION_BETAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)


def norm(value: object) -> str:
    return " ".join(str(value).casefold().split())


def load_json(path: Path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def recall_at_k(ranking: list[str], gold_titles: set[str], k: int) -> float:
    if not gold_titles:
        return 0.0
    return len(set(ranking[:k]) & gold_titles) / len(gold_titles)


def stable_rank(items: list[str], scores: dict[str, float], bonus: dict[str, float] | None = None,
                 beta: float = 0.0, original_order: dict[str, int] | None = None) -> list[str]:
    bonus = bonus or {}
    original_order = original_order or {title: i for i, title in enumerate(items)}
    return [
        title for title, _ in sorted(
            ((title, scores.get(title, 0.0) + beta * bonus.get(title, 0.0)) for title in items),
            key=lambda item: (-item[1], original_order[item[0]]),
        )
    ]


def load_split(dataset: str, split: str) -> tuple[list[dict], dict, dict]:
    if dataset == "hotpotqa":
        examples = load_json(ROOT / "data/hotpotqa_validation_1000.json")["examples"]
        retrieval = {row["id"]: row for row in load_json(ROOT / "results/retrieval_1000.json")["results"]}
        annotations = load_json(ROOT / "data/relik_annotations_1000.json")
        ids = [row["id"] for row in examples]
        if split == "val_500":
            ids = ids[:500]
        elif split == "heldout_500":
            ids = ids[500:1000]
    else:
        manifest = load_json(ROOT / "data/2wiki_dev_500_manifest.json")
        ids = manifest["ids"]
        all_examples = {row["id"]: row for row in load_json(ROOT / "data/2wiki_dev_1000.json")["examples"]}
        examples = [all_examples[qid] for qid in ids]
        retrieval = {row["id"]: row for row in load_json(ROOT / "results/2wiki_retrieval_dev500_alpha_0.10.json")["results"]}
        annotations = load_json(ROOT / "data/2wiki_relik_annotations_1000.json")
    subset = [row for row in examples if row["id"] in set(ids)]
    return subset, retrieval, annotations


def hotpot_full() -> tuple[list[dict], dict, dict]:
    examples = load_json(ROOT / "data/hotpotqa_validation_1000.json")["examples"]
    retrieval = {row["id"]: row for row in load_json(ROOT / "results/retrieval_1000.json")["results"]}
    annotations = load_json(ROOT / "data/relik_annotations_1000.json")
    return examples, retrieval, annotations


def combined_ranking(retrieval: dict, annotation: dict, beta: float = LOCKED_BETA,
                     seed_k: int = SEED_K, title_alpha: float = 0.0) -> list[str]:
    ranking = retrieval["semantic_ranking"]
    scores = retrieval["semantic_scores"]
    doc_entities = annotation["document_entities"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    seed_titles = ranking[:seed_k]
    seed_set = set(seed_titles)
    bridge_entities = {
        norm(entity) for title in seed_titles for entity in doc_entities.get(title, [])
    }
    bonus = {}
    for title in ranking:
        title_norm = norm(title)
        is_bridge = title not in seed_set and title_norm in bridge_entities
        is_title_1hop = title_norm in query_entities
        bonus[title] = float(is_bridge or is_title_1hop)
    return stable_rank(ranking, {title: float(scores.get(title, 0.0)) for title in ranking},
                       bonus, beta)


def one_hop_ranking(retrieval: dict, annotation: dict, alpha: float = 0.10) -> list[str]:
    # The body one-hop baseline is the locked alpha=0.10 hybrid ranking.
    if "hybrid_ranking" in retrieval:
        return list(retrieval["hybrid_ranking"])
    return title_only_ranking(retrieval, annotation)


def title_only_ranking(retrieval: dict, annotation: dict) -> list[str]:
    ranking = retrieval["semantic_ranking"]
    scores = retrieval["semantic_scores"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    bonus = {title: float(norm(title) in query_entities) for title in ranking}
    return stable_rank(ranking, {title: float(scores.get(title, 0.0)) for title in ranking}, bonus, 0.10)


def idf_bridge_ranking(retrieval: dict, annotation: dict, beta: float,
                       df_by_entity: dict[str, int], corpus_size: int,
                       title_alpha: float = 0.0) -> list[str]:
    ranking = retrieval["semantic_ranking"]
    scores = retrieval["semantic_scores"]
    doc_entities = annotation["document_entities"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    seeds = set(ranking[:SEED_K])
    bridge_entities = {
        norm(entity) for title in ranking[:SEED_K] for entity in doc_entities.get(title, [])
    }
    max_idf = max(
        [math.log((corpus_size + 1) / (df_by_entity.get(entity, 0) + 1)) for entity in df_by_entity]
        or [1.0]
    )
    bonus = {}
    for title in ranking:
        title_norm = norm(title)
        if title in seeds:
            weight = 0.0
        elif title_norm in bridge_entities:
            df = df_by_entity.get(title_norm, 0)
            idf = math.log((corpus_size + 1) / (df + 1))
            weight = min(1.0, idf / max_idf) if max_idf > 0 else 0.0
        else:
            weight = 0.0
        if title_norm in query_entities:
            weight = max(weight, 1.0)
        bonus[title] = weight
    return stable_rank(ranking, {title: float(scores.get(title, 0.0)) for title in ranking}, bonus, beta)


def seed_weighted_ranking(retrieval: dict, annotation: dict, beta: float,
                          w2: float) -> list[str]:
    ranking = retrieval["semantic_ranking"]
    scores = retrieval["semantic_scores"]
    doc_entities = annotation["document_entities"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    seed1, seed2 = ranking[:SEED_K]
    bonus = {}
    entities1 = {norm(e) for e in doc_entities.get(seed1, [])}
    entities2 = {norm(e) for e in doc_entities.get(seed2, [])}
    for title in ranking:
        title_norm = norm(title)
        weight = 0.0
        if title not in (seed1, seed2):
            if title_norm in entities1:
                weight = 1.0
            if title_norm in entities2:
                weight = max(weight, w2)
        if title_norm in query_entities:
            weight = max(weight, 1.0)
        bonus[title] = weight
    return stable_rank(ranking, {title: float(scores.get(title, 0.0)) for title in ranking}, bonus, beta)


def margin_gated_ranking(retrieval: dict, annotation: dict, beta: float,
                         gate_threshold: float = 0.05) -> list[str]:
    ranking = retrieval["semantic_ranking"]
    scores = retrieval["semantic_scores"]
    doc_entities = annotation["document_entities"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    seed1, seed2 = ranking[:SEED_K]
    entities1 = {norm(e) for e in doc_entities.get(seed1, [])}
    entities2 = {norm(e) for e in doc_entities.get(seed2, [])}
    gap = abs(float(scores.get(seed1, 0.0)) - float(scores.get(seed2, 0.0)))
    rank2_weight = 1.0 if gap <= gate_threshold else max(0.15, gate_threshold / max(gap, 1e-12))
    bonus = {}
    for title in ranking:
        title_norm = norm(title)
        weight = 0.0
        if title not in (seed1, seed2):
            if title_norm in entities1:
                weight = 1.0
            if title_norm in entities2:
                weight = max(weight, rank2_weight)
        if title_norm in query_entities:
            weight = max(weight, 1.0)
        bonus[title] = weight
    return stable_rank(ranking, {title: float(scores.get(title, 0.0)) for title in ranking}, bonus, beta)


def corroborated_bridge_ranking(retrieval: dict, annotation: dict, beta: float,
                                corroboration_bonus: float = 0.10) -> list[str]:
    ranking = retrieval["semantic_ranking"]
    scores = retrieval["semantic_scores"]
    doc_entities = annotation["document_entities"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    seeds = ranking[:SEED_K]
    seed_sets = [{norm(e) for e in doc_entities.get(seed, [])} for seed in seeds]
    bridge = set().union(*seed_sets) if seed_sets else set()
    bonus = {}
    for title in ranking:
        title_norm = norm(title)
        if title in seeds:
            weight = 0.0
        else:
            in_sets = sum(title_norm in entities for entities in seed_sets)
            title_match = title_norm in query_entities
            if in_sets >= 2:
                weight = 1.0 + corroboration_bonus
            elif title_match and title_norm in bridge:
                weight = 1.0 + corroboration_bonus
            elif title_norm in bridge:
                weight = 1.0
            else:
                weight = 0.0
            if title_match:
                weight = max(weight, 1.0)
        bonus[title] = weight
    return stable_rank(ranking, {title: float(scores.get(title, 0.0)) for title in ranking}, bonus, beta)


def degree_capped_ranking(retrieval: dict, annotation: dict, beta: float,
                          df_by_entity: dict[str, int], max_df: int) -> list[str]:
    ranking = retrieval["semantic_ranking"]
    scores = retrieval["semantic_scores"]
    doc_entities = annotation["document_entities"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    seeds = ranking[:SEED_K]
    bonus = {}
    for title in ranking:
        title_norm = norm(title)
        weight = 0.0
        if title not in seeds:
            for seed in seeds:
                for entity in doc_entities.get(seed, []):
                    entity_norm = norm(entity)
                    if df_by_entity.get(entity_norm, 0) <= max_df and title_norm == entity_norm:
                        weight = 1.0
                        break
        if title_norm in query_entities:
            weight = max(weight, 1.0)
        bonus[title] = weight
    return stable_rank(ranking, {title: float(scores.get(title, 0.0)) for title in ranking}, bonus, beta)


def three_hop_ranking(retrieval: dict, annotation: dict, beta2: float,
                      beta3: float, seed_k: int = 2) -> list[str]:
    ranking = retrieval["semantic_ranking"]
    scores = retrieval["semantic_scores"]
    doc_entities = annotation["document_entities"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    seed_titles = ranking[:seed_k]
    seed_set = set(seed_titles)
    hop2_entities = {norm(e) for t in seed_titles for e in doc_entities.get(t, [])}
    hop2_titles = {t for t in ranking if t not in seed_set and norm(t) in hop2_entities}
    hop3_entities = {norm(e) for t in hop2_titles for e in doc_entities.get(t, [])}
    bonus = {}
    for title in ranking:
        title_norm = norm(title)
        if title in seed_set:
            signal = 0.0
        elif title_norm in hop2_entities:
            signal = beta2
        elif title_norm in hop3_entities:
            signal = beta3
        else:
            signal = 0.0
        if title_norm in query_entities:
            signal = max(signal, beta2)
        bonus[title] = signal
    # Signal values are pre-scaled; beta itself is one in stable_rank.
    return stable_rank(ranking, {title: float(scores.get(title, 0.0)) for title in ranking},
                       bonus, 1.0)


def minmax(values: Iterable[float]) -> list[float]:
    values = list(values)
    lo, hi = (min(values), max(values)) if values else (0.0, 0.0)
    span = hi - lo
    return [(value - lo) / span if span > 0 else 0.0 for value in values]


def zscore(values: Iterable[float]) -> list[float]:
    values = list(values)
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    std = float(np.std(arr))
    mean = float(np.mean(arr))
    return ((arr - mean) / std).tolist() if std > 0 else [0.0] * len(values)


def calibrated_ranking(ranking: list[str], scores: dict[str, float], signal: dict[str, float],
                       mode: str, beta: float) -> list[str]:
    values = [float(scores[title]) for title in ranking]
    if mode == "raw_additive":
        calibrated = values
    elif mode == "zscore":
        calibrated = zscore(values)
    elif mode == "minmax":
        calibrated = minmax(values)
    else:
        n = len(ranking)
        ranks = {title: i + 1 for i, title in enumerate(ranking)}
        calibrated_map = {title: 1.0 / (60 + ranks[title]) for title in ranking}
        return stable_rank(ranking, calibrated_map, signal, beta)
    calibrated_map = {title: calibrated[i] for i, title in enumerate(ranking)}
    return stable_rank(ranking, calibrated_map, signal, beta)


def _prepare_ppr_index(ranking: list[str], annotation: dict, *,
                       directed: bool, hybrid: bool = False,
                       seed_k: int = SEED_K) -> dict:
    """Build a compact transition index once for one candidate subgraph."""
    doc_entities = annotation["document_entities"]
    query_entities = {norm(entity) for entity in annotation["query_entities"]}
    graph: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for title in ranking:
        doc = "d:" + norm(title)
        graph[doc]
        title_entity = norm(title)
        if title_entity:
            graph[doc]["e:" + title_entity] += 2.0
            graph["e:" + title_entity][doc] += 2.0
        for entity in doc_entities.get(title, []):
            ent = "e:" + norm(entity)
            if ent != "e:":
                graph[doc][ent] += 1.0
                graph[ent]
                if not directed:
                    graph[ent][doc] += 1.0

    nodes = sorted(graph)
    if not nodes:
        return {"nodes": [], "src": np.array([], dtype=np.intp),
                "dst": np.array([], dtype=np.intp), "weights": np.array([]),
                "dangling": np.array([], dtype=np.bool_), "personalization": np.array([]),
                "doc_indices": []}
    if directed:
        title_by_norm = {"d:" + norm(title): title for title in ranking}
        for entity_node in (node for node in nodes if node.startswith("e:")):
            title_node = "d:" + entity_node[2:]
            if title_node in title_by_norm:
                graph[entity_node][title_node] += 1.0

    query_seeds = {"e:" + entity for entity in query_entities if "e:" + entity in graph}
    doc_seeds = {
        "d:" + norm(title) for title in ranking[:seed_k]
        if "d:" + norm(title) in graph
    }
    if directed:
        seed_nodes = query_seeds | doc_seeds
    elif query_seeds:
        seed_nodes = query_seeds
    else:
        seed_nodes = set(doc_seeds)
    if hybrid:
        seed_nodes.update(doc_seeds)
    if not seed_nodes:
        seed_nodes = {node for title in ranking if (node := "d:" + norm(title)) in graph}
    if not seed_nodes:
        seed_nodes = {nodes[0]}
    node_index = {node: index for index, node in enumerate(nodes)}
    src, dst, weights = [], [], []
    dangling = np.ones(len(nodes), dtype=np.bool_)
    for node, neighbors in graph.items():
        source = node_index[node]
        total = sum(neighbors.values())
        if total:
            dangling[source] = False
            for neighbor, weight in neighbors.items():
                src.append(source)
                dst.append(node_index[neighbor])
                weights.append(weight / total)
    personalization = np.zeros(len(nodes), dtype=np.float64)
    seed_indices = [node_index[node] for node in seed_nodes]
    personalization[seed_indices] = 1.0 / len(seed_indices)
    return {
        "src": np.asarray(src, dtype=np.intp),
        "dst": np.asarray(dst, dtype=np.intp),
        "weights": np.asarray(weights, dtype=np.float64),
        "dangling": dangling,
        "personalization": personalization,
        "doc_indices": [node_index.get("d:" + norm(title), -1) for title in ranking],
        "node_count": len(nodes),
    }


def _ppr_norm_scores(index: dict, d: float, max_iter: int = 30,
                     tol: float = 1e-6) -> list[float]:
    node_count = index.get("node_count", 0)
    if not node_count:
        return []
    rank = np.full(node_count, 1.0 / node_count, dtype=np.float64)
    for _ in range(max_iter):
        propagated = np.bincount(
            index["dst"],
            weights=rank[index["src"]] * index["weights"],
            minlength=node_count,
        )
        dangling_mass = float(rank[index["dangling"]].sum())
        updated = ((1.0 - d) * index["personalization"]
                   + d * (propagated + dangling_mass / node_count))
        residual = float(np.abs(updated - rank).sum())
        rank = updated
        if residual < tol:
            break
    scores = [
        float(rank[node_index]) if node_index >= 0 else 0.0
        for node_index in index["doc_indices"]
    ]
    return minmax(scores)


def _ppr_hybrid_signal(ranking: list[str], annotation: dict,
                       values: list[float], *, undirected: bool) -> dict[str, float]:
    ppr_map = dict(zip(ranking, values))
    if undirected:
        doc_entities = annotation["document_entities"]
        query_entities = {norm(entity) for entity in annotation["query_entities"]}
        seed_titles = set(ranking[:SEED_K])
        bridge_entities = {
            norm(entity)
            for title in seed_titles
            for entity in doc_entities.get(title, [])
        }
        for title in ranking:
            candidate_entities = {norm(entity) for entity in doc_entities.get(title, [])}
            if title not in seed_titles and (
                norm(title) in bridge_entities
                or norm(title) in query_entities
                or bool(candidate_entities & bridge_entities)
            ):
                ppr_map[title] = min(1.0, ppr_map.get(title, 0.0) + 1.0)
    return ppr_map


def _fuse_ppr(ranking: list[str], semantic_scores: dict[str, float],
              ppr_scores: dict[str, float], gamma: float) -> list[str]:
    return stable_rank(ranking, semantic_scores, ppr_scores, gamma)


def ppr_sparse(ranking: list[str], annotation: dict, d: float,
               gamma: float, hybrid: bool,
               semantic_scores: dict[str, float] | None = None) -> list[str]:
    """Run normalized bipartite PPR; hybrid mode uses top-two BGE nodes."""
    index = _prepare_ppr_index(ranking, annotation, directed=False, hybrid=hybrid)
    ppr_values = _ppr_norm_scores(index, d)
    ppr_map = dict(zip(ranking, ppr_values))
    if hybrid:
        if semantic_scores is None:
            semantic_scores = {title: 1.0 / (rank_index + 1) for rank_index, title in enumerate(ranking)}
        ppr_map = _ppr_hybrid_signal(ranking, annotation, ppr_values, undirected=True)
        return _fuse_ppr(ranking, semantic_scores, ppr_map, gamma)
    return stable_rank(ranking, ppr_map)


def ppr_undirected_hybrid(ranking: list[str], annotation: dict, d: float,
                          gamma: float, semantic_scores: dict[str, float]) -> list[str]:
    """Fair undirected bipartite PPR hybrid, seeded with query entities and top-2 docs."""
    return ppr_sparse(ranking, annotation, d, gamma, True, semantic_scores)


def ppr_directed_hybrid(ranking: list[str], annotation: dict, d: float,
                        gamma: float, semantic_scores: dict[str, float],
                        seed_k: int = 2) -> list[str]:
    """Directed passage -> mentioned entity -> canonical-title passage PPR."""
    index = _prepare_ppr_index(ranking, annotation, directed=True, seed_k=seed_k)
    ppr_map = dict(zip(ranking, _ppr_norm_scores(index, d)))
    return _fuse_ppr(ranking, semantic_scores, ppr_map, gamma)


def df_by_split(examples: list[dict], annotations: dict) -> dict[str, int]:
    df: dict[str, int] = defaultdict(int)
    for example in examples:
        ann = annotations[example["id"]]
        entities = set()
        for values in ann["document_entities"].values():
            entities.update(norm(entity) for entity in values)
        for entity in entities:
            df[entity] += 1
    return dict(df)


def paired_metrics(examples: list[dict], retrieval: dict, annotations: dict,
                   rankings: dict[str, list[str]]) -> dict:
    count = len(examples)
    report = {}
    for method, ranking_map in rankings.items():
        method_report = {}
        for k in TOP_KS:
            recalls = []
            wins = losses = ties = 0
            baseline_recalls = []
            for example in examples:
                gold = set(example["gold_titles"])
                qid = example["id"]
                baseline = recall_at_k(retrieval[qid]["semantic_ranking"], gold, k)
                value = recall_at_k(ranking_map[qid], gold, k)
                recalls.append(value)
                baseline_recalls.append(baseline)
                if value > baseline:
                    wins += 1
                elif value < baseline:
                    losses += 1
                else:
                    ties += 1
            mean = sum(recalls) / count
            baseline = sum(baseline_recalls) / count
            method_report[f"recall@{k}"] = mean
            method_report[f"delta@{k}"] = mean - baseline
            method_report[f"wins@{k}"] = wins
            method_report[f"losses@{k}"] = losses
            method_report[f"ties@{k}"] = ties
            method_report[f"bootstrap_ci@{k}"] = bootstrap_ci(recalls, baseline_recalls)
            method_report[f"sign_test_p@{k}"] = sign_test_p(
                [v - b for v, b in zip(recalls, baseline_recalls)]
            )
        report[method] = method_report
    return report


def bootstrap_ci(values: list[float], baseline: list[float], n_boot: int = 10000,
                 seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    n = len(values)
    diffs = []
    values_arr = np.asarray(values)
    baseline_arr = np.asarray(baseline)
    for _ in range(n_boot):
        indices = rng.integers(0, n, n)
        diffs.append(float(values_arr[indices].mean() - baseline_arr[indices].mean()))
    diffs.sort()
    return [float(diffs[250]), float(diffs[9750])]


def sign_test_p(deltas: list[float]) -> float:
    wins = sum(delta > 1e-12 for delta in deltas)
    losses = sum(delta < -1e-12 for delta in deltas)
    n = wins + losses
    if n == 0:
        return 1.0
    smaller = min(wins, losses)
    probability = sum(
        math.comb(n, k) / (2.0 ** n) for k in range(smaller + 1)
    )
    return min(1.0, 2.0 * probability)


def tune_key(row: dict) -> tuple:
    return (-row["recall@2"], -row["recall@5"], row["hyperparameter"])


def evaluate_split(examples: list[dict], retrieval: dict, annotations: dict,
                   methods: dict[str, dict[str, list[str]]]) -> dict:
    count = len(examples)
    report = {}
    for method, ranking_map in methods.items():
        row = {}
        for k in TOP_KS:
            recalls = []
            bge_recalls = []
            wins = losses = ties = 0
            for example in examples:
                gold = set(example["gold_titles"])
                qid = example["id"]
                value = recall_at_k(ranking_map[qid], gold, k)
                baseline = recall_at_k(retrieval[qid]["semantic_ranking"], gold, k)
                recalls.append(value)
                bge_recalls.append(baseline)
                wins += value > baseline
                losses += value < baseline
                ties += value == baseline
            mean = sum(recalls) / count
            row[f"recall@{k}"] = mean
            row[f"delta@{k}"] = mean - sum(bge_recalls) / count
            row[f"wins@{k}"] = wins
            row[f"losses@{k}"] = losses
            row[f"ties@{k}"] = ties
            row[f"bootstrap_ci@{k}"] = bootstrap_ci(recalls, bge_recalls)
            row[f"sign_test_p@{k}"] = sign_test_p(
                [value - baseline for value, baseline in zip(recalls, bge_recalls)]
            )
        report[method] = row
    return report


def build_candidate_rankings(examples: list[dict], retrieval: dict, annotations: dict,
                            df: dict[str, int], corpus_size: int,
                            params: dict) -> dict[str, dict[str, list[str]]]:
    rankings = defaultdict(dict)
    for example in examples:
        qid = example["id"]
        ret = retrieval[qid]
        ann = annotations[qid]
        rankings["bge"][qid] = ret["semantic_ranking"]
        rankings["one_hop_body"][qid] = one_hop_ranking(ret, ann)
        rankings["one_hop_title"][qid] = title_only_ranking(ret, ann)
        rankings["two_hop_combined"][qid] = combined_ranking(ret, ann)
        rankings["ppr_query_seeded"][qid] = ppr_sparse(
            ret["semantic_ranking"], ann, params["ppr_undirected_d"],
            params["ppr_undirected_gamma"], False
        )
        rankings["ppr_undirected_hybrid"][qid] = ppr_undirected_hybrid(
            ret["semantic_ranking"], ann, params["ppr_undirected_d"],
            params["ppr_undirected_gamma"], ret["semantic_scores"]
        )
        rankings["ppr_directed_hybrid"][qid] = ppr_directed_hybrid(
            ret["semantic_ranking"], ann, params["ppr_directed_d"],
            params["ppr_directed_gamma"], ret["semantic_scores"]
        )
        rankings["idf_weighted"][qid] = idf_bridge_ranking(
            ret, ann, params["idf_beta"], df, corpus_size
        )
        rankings["seed_weighted"][qid] = seed_weighted_ranking(
            ret, ann, params["seed_beta"], params["w2"]
        )
        rankings["margin_gated_two_hop"][qid] = margin_gated_ranking(
            ret, ann, params["seed_beta"], 0.05
        )
        rankings["bidirectional_or_corroborated_bridge"][qid] = corroborated_bridge_ranking(
            ret, ann, params["seed_beta"], 0.10
        )
        rankings["degree_capped_bridge"][qid] = degree_capped_ranking(
            ret, ann, params["seed_beta"], df, 100
        )
        rankings["three_hop"][qid] = three_hop_ranking(
            ret, ann, params["beta2"], params["beta3"]
        )
        signal = {title: combined_signal(ret, ann, title) for title in ret["semantic_ranking"]}
        rankings["calibrated"][qid] = calibrated_ranking(
            ret["semantic_ranking"], ret["semantic_scores"], signal,
            params["calibration_mode"], params["calibration_beta"]
        )
    return rankings


def combined_signal(retrieval: dict, annotation: dict, title: str) -> float:
    ranking = retrieval["semantic_ranking"]
    seeds = set(ranking[:SEED_K])
    doc_entities = annotation["document_entities"]
    bridge = {norm(e) for t in ranking[:SEED_K] for e in doc_entities.get(t, [])}
    query = {norm(e) for e in annotation["query_entities"]}
    title_norm = norm(title)
    return float((title not in seeds and title_norm in bridge) or title_norm in query)


def tune_scalar(examples: list[dict], retrieval: dict, annotations: dict,
                grid: Iterable[float], builder) -> tuple[float, dict]:
    best = None
    best_key = None
    for hyperparameter in grid:
        rankings = defaultdict(dict)
        for example in examples:
            qid = example["id"]
            rankings["method"][qid] = builder(retrieval[qid], annotations[qid], hyperparameter)
        report = evaluate_split(examples, retrieval, annotations, rankings)
        row = report["method"]
        row["hyperparameter"] = hyperparameter
        key = tune_key(row)
        if best_key is None or key < best_key:
            best_key = key
            best = hyperparameter
    return best, {"best": best}


def tune_ppr(examples: list[dict], retrieval: dict, annotations: dict) -> dict:
    undirected_best_key = None
    undirected_params = None
    directed_best_key = None
    directed_params = None
    prepared = {}
    for example in examples:
        qid = example["id"]
        ranking = retrieval[qid]["semantic_ranking"]
        annotation = annotations[qid]
        prepared[qid] = (
            _prepare_ppr_index(ranking, annotation, directed=False, hybrid=True),
            _prepare_ppr_index(ranking, annotation, directed=True),
        )
    for d in PPR_DAMPINGS:
        ppr_scores = {}
        for example in examples:
            qid = example["id"]
            ranking = retrieval[qid]["semantic_ranking"]
            undirected_index, directed_index = prepared[qid]
            ppr_scores[qid] = (
                _ppr_hybrid_signal(
                    ranking, annotations[qid], _ppr_norm_scores(undirected_index, d),
                    undirected=True,
                ),
                dict(zip(ranking, _ppr_norm_scores(directed_index, d))),
            )
        for gamma in PPR_GAMMAS:
            undirected_rankings = {}
            directed_rankings = {}
            for example in examples:
                qid = example["id"]
                ret = retrieval[qid]
                undirected_signal, directed_signal = ppr_scores[qid]
                undirected_rankings[qid] = _fuse_ppr(
                    ret["semantic_ranking"], ret["semantic_scores"], undirected_signal, gamma
                )
                directed_rankings[qid] = _fuse_ppr(
                    ret["semantic_ranking"], ret["semantic_scores"], directed_signal, gamma
                )
            u2 = sum(recall_at_k(undirected_rankings[e["id"]], set(e["gold_titles"]), 2) for e in examples) / len(examples)
            u5 = sum(recall_at_k(undirected_rankings[e["id"]], set(e["gold_titles"]), 5) for e in examples) / len(examples)
            u_key = (-u2, -u5, d, gamma)
            if undirected_best_key is None or u_key < undirected_best_key:
                undirected_best_key = u_key
                undirected_params = {"ppr_undirected_d": d, "ppr_undirected_gamma": gamma}
            d2 = sum(recall_at_k(directed_rankings[e["id"]], set(e["gold_titles"]), 2) for e in examples) / len(examples)
            d5 = sum(recall_at_k(directed_rankings[e["id"]], set(e["gold_titles"]), 5) for e in examples) / len(examples)
            d_key = (-d2, -d5, d, gamma)
            if directed_best_key is None or d_key < directed_best_key:
                directed_best_key = d_key
                directed_params = {"ppr_directed_d": d, "ppr_directed_gamma": gamma}
    result = {
        **undirected_params,
        **directed_params,
        "ppr_undirected_val_r2": -undirected_best_key[0],
        "ppr_directed_val_r2": -directed_best_key[0],
    }
    for method in ("ppr_undirected_val_r2", "ppr_directed_val_r2"):
        if result[method] < 0.7410:
            raise AssertionError(f"{method}={result[method]:.4f} below BGE 0.7410")
    return result


def validate_parity() -> dict:
    hotpot, hotpot_retrieval, hotpot_annotations = hotpot_full()
    rankings = defaultdict(dict)
    for example in hotpot:
        qid = example["id"]
        rankings["method"][qid] = combined_ranking(hotpot_retrieval[qid], hotpot_annotations[qid])
    hotpot_report = evaluate_split(hotpot, hotpot_retrieval, hotpot_annotations, rankings)
    hp = hotpot_report["method"]
    if abs(hp["recall@2"] - 0.8250) > 1e-12:
        raise AssertionError(f"Hotpot full combined R@2={hp['recall@2']}, expected 0.8250")
    if (hp["wins@2"], hp["losses@2"], hp["ties@2"]) != (211, 59, 730):
        raise AssertionError("Hotpot full combined W/L/T parity failed")

    wiki_examples, wiki_retrieval, wiki_annotations = load_split("2wiki", "dev_500")
    wiki_rankings = defaultdict(dict)
    for example in wiki_examples:
        qid = example["id"]
        wiki_rankings["method"][qid] = combined_ranking(wiki_retrieval[qid], wiki_annotations[qid])
    wiki_report = evaluate_split(wiki_examples, wiki_retrieval, wiki_annotations, wiki_rankings)
    w = wiki_report["method"]
    if abs(w["recall@2"] - 0.8165) > 1e-12:
        raise AssertionError(f"2Wiki combined R@2={w['recall@2']}, expected 0.8165")
    if (w["wins@2"], w["losses@2"], w["ties@2"]) != (136, 19, 345):
        raise AssertionError("2Wiki combined W/L/T parity failed")
    return {"hotpotqa_full": hp, "2wiki_dev500": w}


def bm25_shared_candidates(examples: list[dict], corpus_annotations: dict) -> list[list[str]]:
    corpus, stats = unique_corpus(examples)
    lex_documents = [f"{doc['title']} {doc['text']}" for doc in corpus]
    scores = BM25OkapiFallback(lex_documents)
    return []


def bm25_shared_results(hotpot_examples: list[dict], hotpot_annotations: dict,
                        wiki_examples: list[dict], wiki_annotations: dict,
                        locked_params: dict) -> dict:
    result = {}
    for dataset_name, examples, annotations in (
        ("hotpotqa", hotpot_examples, hotpot_annotations),
        ("2wiki", wiki_examples, wiki_annotations),
    ):
        corpus, stats = unique_corpus(examples)
        lex_documents = [f"{doc['title']} {doc['text']}" for doc in corpus]
        scorer = BM25OkapiFallback(lex_documents)
        title_lookup = defaultdict(set)
        for ann in annotations.values():
            for title, entities in ann["document_entities"].items():
                title_lookup[norm(title)].update(norm(entity) for entity in entities)
        dataset_result = {"corpus_unique_passages": stats["unique_title_text_pairs"]}
        for k_depth in (10, 20, 50):
            rankings = {
                f"bm25_shared_pool_top{k_depth}": {},
                "ppr_undirected_hybrid": {},
                "ppr_directed_hybrid": {},
                "two_hop_combined": {},
                "seed_weighted": {},
            }
            baseline_retrieval = {}
            for example in examples:
                qid = example["id"]
                bm25_scores = scorer.get_scores(tokenize(example["question"]))
                top = sorted(range(len(corpus)), key=lambda i: (-bm25_scores[i], i))[:k_depth]
                titles = [corpus[i]["title"] for i in top]
                bm25_name = f"bm25_shared_pool_top{k_depth}"
                rankings[bm25_name][qid] = titles
                baseline_retrieval[qid] = {"semantic_ranking": titles}
                doc_lookup = {
                    title: list(title_lookup[norm(title)])
                    for title in titles if norm(title) in title_lookup
                }
                combined_ann = {
                    "query_entities": annotations[qid]["query_entities"],
                    "document_entities": doc_lookup,
                }
                normalized_scores = minmax([float(bm25_scores[i]) for i in top])
                fake_retrieval = {
                    "semantic_ranking": titles,
                    "semantic_scores": {title: value for title, value in zip(titles, normalized_scores)},
                }
                rankings["two_hop_combined"][qid] = combined_ranking(
                    fake_retrieval, combined_ann, beta=locked_params["bm25_beta"], seed_k=SEED_K
                )
                rankings["seed_weighted"][qid] = seed_weighted_ranking(
                    fake_retrieval, combined_ann, locked_params["seed_beta"], locked_params["w2"]
                )
                rankings["ppr_undirected_hybrid"][qid] = ppr_undirected_hybrid(
                    titles, combined_ann, locked_params["ppr_undirected_d"],
                    locked_params["ppr_undirected_gamma"], fake_retrieval["semantic_scores"]
                )
                rankings["ppr_directed_hybrid"][qid] = ppr_directed_hybrid(
                    titles, combined_ann, locked_params["ppr_directed_d"],
                    locked_params["ppr_directed_gamma"], fake_retrieval["semantic_scores"]
                )
            dataset_result[f"top_{k_depth}"] = {
                "report": evaluate_split(examples, baseline_retrieval, annotations, rankings),
            }
        result[dataset_name] = dataset_result
    return result


def table_md(title: str, report: dict, split_names: list[str]) -> str:
    lines = [f"### {title}", "| Method | Split | R@2 | R@5 | Delta vs BGE R@2 | W/L/T R@2 |",
             "|---|---|---:|---:|---:|---:|"]
    for split in split_names:
        for method, row in report[split].items():
            wlt = f"{row['wins@2']}/{row['losses@2']}/{row['ties@2']}"
            lines.append(
                f"| {method} | {split} | {row['recall@2']:.4f} | {row['recall@5']:.4f} "
                f"| {row['delta@2']:+.4f} | {wlt} |"
            )
    return "\n".join(lines)


def table_tex(title: str, report: dict, split_names: list[str]) -> str:
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\begin{tabular}{llrrrr}",
        "\\topslash",
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{" + title.replace("%", "\\%") + "}",
        "\\begin{tabular}{llrrrr}",
        "\\toprule",
        "Method & Split & R@2 & R@5 & $\\Delta$ R@2 & W/L/T &",
        "\\midrule",
    ]
    for split in split_names:
        for method, row in report[split].items():
            wlt = f"{row['wins@2']}/{row['losses@2']}/{row['ties@2']}"
            lines.append(
                f"{method} & {split} & {row['recall@2']:.4f} & {row['recall@5']:.4f} "
                f"& {row['delta@2']:+.4f} & {wlt} \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main() -> None:
    parity = validate_parity()

    val_examples, val_retrieval, val_annotations = load_split("hotpotqa", "val_500")
    val_df = df_by_split(val_examples, val_annotations)

    ppr_params = tune_ppr(val_examples, val_retrieval, val_annotations)
    idf_best, _ = tune_scalar(
        val_examples, val_retrieval, val_annotations, IDF_BETAS,
        lambda ret, ann, beta: idf_bridge_ranking(
            ret, ann, beta, val_df, len(val_df)
        ),
    )

    seed_best = None
    seed_best_key = None
    for beta in DISTRACTOR_BETAS:
        for w2 in SEED_WEIGHTS:
            ranking_map = {
                e["id"]: seed_weighted_ranking(val_retrieval[e["id"]], val_annotations[e["id"]], beta, w2)
                for e in val_examples
            }
            r2 = sum(recall_at_k(rank, set(e["gold_titles"]), 2) for e, rank in zip(val_examples, [ranking_map[e["id"]] for e in val_examples])) / len(val_examples)
            r5 = sum(recall_at_k(rank, set(e["gold_titles"]), 5) for e, rank in zip(val_examples, [ranking_map[e["id"]] for e in val_examples])) / len(val_examples)
            key = (-r2, -r5, beta, w2)
            if seed_best_key is None or key < seed_best_key:
                seed_best_key = key
                seed_best = {"seed_beta": beta, "w2": w2}

    beta2_beta3_best = None
    key_best = None
    for beta2 in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30):
        for beta3 in BETA_3_VALUES:
            for constrained in (True, False):
                if constrained and beta3 > beta2:
                    continue
                ranking_map = {
                    e["id"]: three_hop_ranking(val_retrieval[e["id"]], val_annotations[e["id"]], beta2, beta3)
                    for e in val_examples
                }
                r2 = sum(recall_at_k(ranking_map[e["id"]], set(e["gold_titles"]), 2) for e in val_examples) / len(val_examples)
                r5 = sum(recall_at_k(ranking_map[e["id"]], set(e["gold_titles"]), 5) for e in val_examples) / len(val_examples)
                key = (-r2, -r5, beta2, beta3, constrained)
                if key_best is None or key < key_best:
                    key_best = key
                    beta2_beta3_best = {"beta2": beta2, "beta3": beta3, "constrained": constrained}

    calibration_best = None
    calibration_key = None
    for mode in ("raw_additive", "zscore", "minmax", "rrf"):
        betas = (0.0,) if mode in ("raw_additive", "rrf") else CALIBRATION_BETAS
        for beta in betas:
            ranking_map = {}
            for e in val_examples:
                ret = val_retrieval[e["id"]]
                ann = val_annotations[e["id"]]
                signal = {title: combined_signal(ret, ann, title) for title in ret["semantic_ranking"]}
                ranking_map[e["id"]] = calibrated_ranking(
                    ret["semantic_ranking"], ret["semantic_scores"], signal, mode, beta
                )
            r2 = sum(recall_at_k(ranking_map[e["id"]], set(e["gold_titles"]), 2) for e in val_examples) / len(val_examples)
            r5 = sum(recall_at_k(ranking_map[e["id"]], set(e["gold_titles"]), 5) for e in val_examples) / len(val_examples)
            key = (-r2, -r5, beta, mode)
            if calibration_key is None or key < calibration_key:
                calibration_key = key
                calibration_best = {"calibration_mode": mode, "calibration_beta": beta}

    params = {
        **ppr_params,
        "idf_beta": idf_best,
        **seed_best,
        **beta2_beta3_best,
        **calibration_best,
        "bm25_beta": 0.30,
    }

    split_report = {}
    split_runtime = {}
    for dataset_name, split_name in (
        ("hotpotqa", "val_500"), ("hotpotqa", "heldout_500"),
        ("hotpotqa", "full_1000"), ("2wiki", "dev_500"),
    ):
        if split_name == "full_1000":
            examples, retrieval, annotations = hotpot_full()
        else:
            examples, retrieval, annotations = load_split(dataset_name, split_name)
        df = df_by_split(examples, annotations)
        started = time.perf_counter()
        rankings = build_candidate_rankings(examples, retrieval, annotations, df, len(df), params)
        split_report[f"{dataset_name}_{split_name}"] = evaluate_split(
            examples, retrieval, annotations, rankings
        )
        if split_name == "hotpotqa_val_500":
            bge_r2 = split_report[split_name]["bge"]["recall@2"]
            if split_report[split_name]["ppr_query_seeded"]["recall@2"] == bge_r2:
                raise AssertionError("Query-seeded PPR must not tie BGE R@2 on HotpotQA val_500")
            for method in ("ppr_undirected_hybrid", "ppr_directed_hybrid"):
                row = split_report[split_name][method]
                if row["recall@2"] < bge_r2 or row["wins@2"] + row["losses@2"] == 0:
                    raise AssertionError(
                        f"{method} must match/exceed BGE R@2 and change top-2 rankings on val_500"
                    )
        split_runtime[f"{dataset_name}_{split_name}_ms_per_query"] = (
            (time.perf_counter() - started) * 1000 / len(examples)
        )

    hotpot_full_examples, _, hotpot_full_annotations = hotpot_full()
    wiki_examples, _, wiki_annotations = load_split("2wiki", "dev_500")
    shared = bm25_shared_results(
        hotpot_full_examples, hotpot_full_annotations,
        wiki_examples, wiki_annotations, params
    )

    output = {
        "configuration": {
            "cpu_only": True,
            "seed_k": SEED_K,
            "locked_beta": LOCKED_BETA,
            "normalization": " '.join(str(x).casefold().split())",
            "tuning_split": "HotpotQA val_500",
            "bootstrap": {"n_boot": 10000, "seed": 42},
            "locked_params": params,
        },
        "parity_assertions": parity,
        "splits": split_report,
        "shared_pool_bm25": shared,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    json_path = ROOT / "results/graph_baselines.json"
    json_path.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    timing_path = ROOT / "results/graph_baselines_timing.json"
    timing_path.write_text(
        json.dumps({"runtime_ms_per_query": split_runtime}, indent=2) + "\n",
        encoding="utf-8",
    )

    md = "# Graph and Weighted Baselines\n\n" + table_md(
        "Per-question 10-doc pools",
        split_report,
        list(split_report),
    )
    md += "\n\n## Locked Hyperparameters\n\n"
    md += "| Parameter | Value |\n|---|---:|\n"
    for key, value in params.items():
        md += f"| {key} | {value} |\n"
    md_path = ROOT / "results/graph_baselines_tables.md"
    md_path.write_text(md + "\n", encoding="utf-8")
    tex_path = ROOT / "results/graph_baselines_tables.tex"
    tex_path.write_text(table_tex("Per-question 10-doc Pools", split_report, list(split_report)),
                         encoding="utf-8")

    print(md)
    print(f"Saved: {json_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
