"""Offline stratification, hybrid seed selection, and adaptive-beta experiment."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bm25_baseline import (
    BM25OkapiFallback,
    passage_text,
    tokenize,
    unique_corpus,
)
from eval_graph_and_weighted_baselines import (
    LOCKED_BETA,
    combined_ranking,
    hotpot_full,
    load_split,
    minmax as graph_minmax,
    norm,
    ppr_directed_hybrid,
    seed_weighted_ranking,
    stable_rank,
)
from eval_prf_and_full_metrics import (
    full_support_at_k,
    recall_at_k,
    rm3_ranking,
)

ADAPTIVE_C_GRID = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0)
METHODS = (
    "first_stage",
    "one_hop_title",
    "rm3_lexical_prf",
    "ppr_directed_hybrid",
    "two_hop_combined",
    "seed_weighted",
)


def bootstrap_ci(values: list[float], n_boot: int = 10000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=np.float64)
    boot = np.asarray([
        arr[rng.integers(0, len(arr), len(arr))].mean()
        for _ in range(n_boot)
    ])
    boot.sort()
    lo = boot[max(0, int(math.floor(0.025 * n_boot)))]
    hi = boot[min(n_boot - 1, int(math.ceil(0.975 * n_boot)))]
    return [float(lo), float(hi)]


def metrics(examples: list[dict], ranking_map: dict[str, list[str]]) -> dict[str, float]:
    r2 = r5 = fs2 = fs4 = 0.0
    for ex in examples:
        rank = ranking_map[ex["id"]]
        gold = set(ex["gold_titles"])
        r2 += recall_at_k(rank, gold, 2)
        r5 += recall_at_k(rank, gold, 5)
        fs2 += full_support_at_k(rank, gold, 2)
        fs4 += full_support_at_k(rank, gold, 4)
    n = len(examples)
    return {"R@2": r2/n, "R@5": r5/n, "FS@2": fs2/n, "FS@4": fs4/n}


def method_maps(
    examples: list[dict],
    retrieval: dict,
    annotations: dict,
    locked_params: dict,
    rm3_gamma: float,
) -> dict[str, dict[str, list[str]]]:
    maps: dict[str, dict[str, list[str]]] = {
        "first_stage": {}, "one_hop_title": {}, "rm3_lexical_prf": {},
        "ppr_directed_hybrid": {}, "two_hop_combined": {}, "seed_weighted": {},
    }
    for ex in examples:
        qid, ret, ann = ex["id"], retrieval[ex["id"]], annotations[ex["id"]]
        ranking = ret["semantic_ranking"]
        maps["first_stage"][qid] = ranking
        query_entities = {norm(v) for v in ann["query_entities"]}
        bonus = {title: float(norm(title) in query_entities) for title in ranking}
        maps["one_hop_title"][qid] = stable_rank(
            ranking, {t: float(ret["semantic_scores"].get(t, 0.0)) for t in ranking},
            bonus, 0.10,
        )
        maps["two_hop_combined"][qid] = combined_ranking(
            ret, ann, beta=LOCKED_BETA
        )
        maps["ppr_directed_hybrid"][qid] = ppr_directed_hybrid(
            ranking,
            ann,
            locked_params["ppr_directed_d"],
            locked_params["ppr_directed_gamma"],
            ret["semantic_scores"],
        )
        maps["seed_weighted"][qid] = seed_weighted_ranking(
            ret,
            ann,
            beta=locked_params["seed_beta"],
            w2=locked_params["w2"],
        )
        local_documents = {doc["title"]: passage_text(doc) for doc in ex["documents"]}
        maps["rm3_lexical_prf"][qid] = rm3_ranking(
            ex["question"],
            ranking,
            ranking,
            [local_documents[title] for title in ranking],
            ret["semantic_scores"],
            fb_docs=2,
            fb_terms=20,
            lambda_rm3=0.5,
            gamma_rm3=rm3_gamma,
        )
    return maps


def tertiles(examples: list[dict]) -> dict[str, list[dict]]:
    lengths = sorted((len(str(ex["question"]).split()), ex["id"]) for ex in examples)
    boundaries = np.quantile([x[0] for x in lengths], [1/3, 2/3])
    out = {"short": [], "medium": [], "long": []}
    for ex in examples:
        length = len(str(ex["question"]).split())
        bucket = "short" if length <= boundaries[0] else ("medium" if length <= boundaries[1] else "long")
        out[bucket].append(ex)
    return out


def entity_strata(examples: list[dict], annotations: dict) -> dict[str, list[dict]]:
    out = {"0": [], "1": [], "2+": []}
    for ex in examples:
        count = len(set(norm(v) for v in annotations[ex["id"]]["query_entities"]))
        bucket = "0" if count == 0 else ("1" if count == 1 else "2+")
        out[bucket].append(ex)
    return out


def gold_count_strata(examples: list[dict]) -> dict[str, list[dict]]:
    out = {"2-gold": [], ">2-gold": []}
    for ex in examples:
        (out["2-gold"] if len(set(ex["gold_titles"])) == 2 else out[">2-gold"]).append(ex)
    return out


def lexical_gap_strata(examples: list[dict]) -> dict[str, list[dict]]:
    scored = []
    for ex in examples:
        question = set(tokenize(ex["question"]))
        gold_text = set()
        for doc in ex["documents"]:
            if doc["title"] in ex["gold_titles"]:
                gold_text.update(tokenize(doc.get("text", " ".join(doc.get("sentences", [])))))
        scored.append((len(question & gold_text) / max(1, len(question)), ex))
    vals = [x[0] for x in scored]
    median = float(np.median(vals))
    return {
        "low_gap": [ex for overlap, ex in scored if overlap <= median],
        "high_overlap": [ex for overlap, ex in scored if overlap > median],
    }


def minmax(values: list[float]) -> list[float]:
    lo, hi = min(values), max(values)
    return [(v-lo)/(hi-lo) if hi > lo else 0.0 for v in values]


def hybrid_seed_titles(
    ret: dict, bm25_scores: list[float], alpha: float, seed_k: int = 2
) -> list[str]:
    ranking = ret["semantic_ranking"]
    titles = ranking[:len(bm25_scores)]
    if alpha == 1.0:
        return list(ranking[:seed_k])
    bge = [float(ret["semantic_scores"].get(t, 0.0)) for t in titles]
    bm = minmax(bm25_scores)
    bg = minmax(bge)
    hybrid = [(alpha*x + (1-alpha)*y) for x, y in zip(bg, bm)]
    order = sorted(range(len(titles)), key=lambda i: (-hybrid[i], i))
    return [titles[i] for i in order[:seed_k]]


def rerank_from_seed_titles(
    ret: dict, ann: dict, seed_titles: list[str], beta: float = LOCKED_BETA
) -> list[str]:
    ranking = ret["semantic_ranking"]
    seed_set = set(seed_titles)
    bridge = {
        norm(entity)
        for seed in seed_titles
        for entity in ann["document_entities"].get(seed, [])
    }
    query_entities = {norm(entity) for entity in ann["query_entities"]}
    bonus = {
        title: float(
            (title not in seed_set and norm(title) in bridge)
            or norm(title) in query_entities
        )
        for title in ranking
    }
    return stable_rank(
        ranking,
        {title: float(ret["semantic_scores"].get(title, 0.0)) for title in ranking},
        bonus,
        beta,
    )


def hybrid_seed_ranking(
    ret: dict,
    bm25_scores: list[float],
    alpha: float,
    ann: dict,
    beta: float = LOCKED_BETA,
) -> list[str]:
    seeds = hybrid_seed_titles(ret, bm25_scores, alpha)
    ranking = rerank_from_seed_titles(ret, ann, seeds, beta)
    if alpha == 1.0 and ranking != combined_ranking(ret, ann, beta=LOCKED_BETA):
        raise AssertionError("alpha=1.0 must be identical to locked BGE two-hop ranking")
    return ranking


def evaluate_hybrid_alpha(
    examples: list[dict], retrieval: dict, annotations: dict, alpha: float
) -> dict:
    wins = losses = ties = displacement = identity_count = 0
    deltas = []
    for ex in examples:
        qid = ex["id"]
        ret, ann = retrieval[qid], annotations[qid]
        ranking = ret["semantic_ranking"]
        documents = {doc["title"]: passage_text(doc) for doc in ex["documents"]}
        candidate_titles = ranking[:10]
        bm25 = BM25OkapiFallback([documents[title] for title in candidate_titles])
        bm25_scores = bm25.get_scores(ex["question"])
        hybrid_seeds = hybrid_seed_titles(ret, bm25_scores, alpha)
        locked_seeds = list(ranking[:2])
        hybrid_rank = rerank_from_seed_titles(ret, ann, hybrid_seeds)
        locked_rank = combined_ranking(ret, ann, beta=LOCKED_BETA)
        if alpha == 1.0:
            if hybrid_seeds != locked_seeds or hybrid_rank != locked_rank:
                raise AssertionError(
                    f"alpha=1.0 failed exact seed/ranking identity for {qid}"
                )
            identity_count += 1
        gold = set(ex["gold_titles"])
        hybrid_r2 = recall_at_k(hybrid_rank, gold, 2)
        locked_r2 = recall_at_k(locked_rank, gold, 2)
        wins += hybrid_r2 > locked_r2
        losses += hybrid_r2 < locked_r2
        ties += hybrid_r2 == locked_r2
        deltas.append(hybrid_r2 - locked_r2)
        bridge_entities = {
            norm(entity)
            for seed in hybrid_seeds
            for entity in ann["document_entities"].get(seed, [])
        }
        query_entities = {norm(entity) for entity in ann["query_entities"]}
        displaced_by_bridge = any(
            title not in gold
            and (norm(title) in bridge_entities or norm(title) in query_entities)
            for title in hybrid_rank[:2]
        )
        if hybrid_r2 < recall_at_k(ranking, gold, 2) and displaced_by_bridge:
            displacement += 1
    if alpha == 1.0 and (wins, losses, ties) != (0, 0, len(examples)):
        raise AssertionError(
            f"alpha=1.0 must have W/L/T=0/0/{len(examples)}, "
            f"got {wins}/{losses}/{ties}"
        )
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "R@2_delta_vs_locked": sum(deltas) / len(deltas),
        "distractor_bridge_displacement": displacement,
        "identity_queries": identity_count,
    }


def adaptive_beta(scores: list[float], rule: str, c: float) -> float:
    if not scores:
        raise ValueError("adaptive beta requires at least one candidate score")
    arr = np.asarray(scores, dtype=np.float64)
    if rule == "std":
        scale = float(np.std(arr))
    elif rule == "range":
        scale = float(np.max(arr) - np.min(arr))
    elif rule == "iqr":
        q75, q25 = np.percentile(arr, [75, 25])
        scale = float(q75 - q25)
    else:
        raise ValueError(f"unknown adaptive beta rule: {rule}")
    return c * scale


def evaluate_adaptive_target(examples: list[dict], contexts: dict, c: float, rule: str) -> dict:
    rankings = {
        f"fixed_beta_{beta:.2f}": {}
        for beta in (0.15, 0.30)
    }
    rankings["adaptive"] = {}
    for ex in examples:
        qid = ex["id"]
        ret, ann, top_k_scores = contexts[qid]
        beta = adaptive_beta(top_k_scores, rule, c)
        for fixed_beta in (0.15, 0.30):
            rankings[f"fixed_beta_{fixed_beta:.2f}"][qid] = combined_ranking(
                ret, ann, beta=fixed_beta
            )
        rankings["adaptive"][qid] = combined_ranking(ret, ann, beta=beta)
    return {method: metrics(examples, ranking_map) for method, ranking_map in rankings.items()}


def bge_contexts(examples: list[dict], retrieval: dict, annotations: dict) -> dict:
    contexts = {}
    for ex in examples:
        ret = retrieval[ex["id"]]
        top_titles = ret["semantic_ranking"][:10]
        contexts[ex["id"]] = (
            ret,
            annotations[ex["id"]],
            [float(ret["semantic_scores"].get(title, 0.0)) for title in top_titles],
        )
    return contexts


def shared_pool_contexts(examples: list[dict], annotations: dict) -> dict[int, dict]:
    corpus, _ = unique_corpus(examples)
    scorer = BM25OkapiFallback(
        [f"{doc['title']} {doc['text']}" for doc in corpus]
    )
    title_lookup: dict[str, set[str]] = {}
    for annotation in annotations.values():
        for title, entities in annotation["document_entities"].items():
            title_lookup.setdefault(norm(title), set()).update(
                norm(entity) for entity in entities
            )
    by_k = {20: {}, 100: {}}
    for ex in examples:
        raw_scores = scorer.get_scores(ex["question"])
        top = sorted(range(len(corpus)), key=lambda index: (-raw_scores[index], index))[:100]
        ann = annotations[ex["id"]]
        for k in (20, 100):
            selected = top[:k]
            titles = [corpus[index]["title"] for index in selected]
            score_values = [float(raw_scores[index]) for index in selected]
            normalized = minmax(score_values)
            doc_entities = {
                title: list(title_lookup[norm(title)])
                for title in titles
                if norm(title) in title_lookup
            }
            shared_ann = {
                "query_entities": ann["query_entities"],
                "document_entities": doc_entities,
            }
            ret = {
                "semantic_ranking": titles,
                "semantic_scores": dict(zip(titles, normalized)),
            }
            by_k[k][ex["id"]] = (ret, shared_ann, normalized)
    return by_k


def assert_stratification_parity(
    examples: list[dict], gold_strata: dict, maps: dict, full_metrics: dict
) -> None:
    full_rows = full_metrics["metrics"]["2wiki_dev_500"]
    artifact_methods = {
        "first_stage": "bge",
        "one_hop_title": "one_hop_title",
        "rm3_lexical_prf": "rm3_lexical_prf",
        "ppr_directed_hybrid": "ppr_directed_hybrid",
        "two_hop_combined": "two_hop_combined",
        "seed_weighted": "seed_weighted",
    }
    metric_names = ("R@2", "R@5", "FS@2")
    total = len(examples)
    for method, artifact_method in artifact_methods.items():
        for metric_name in metric_names:
            weighted = sum(
                len(subset) * gold_strata[stratum][method][metric_name]
                for stratum, subset in gold_count_strata(examples).items()
            ) / total
            expected = full_rows[artifact_method][metric_name]
            if abs(weighted - expected) > 1e-9:
                raise AssertionError(
                    f"2Wiki stratification parity failed for {method} "
                    f"{metric_name}: weighted={weighted:.12f}, expected={expected:.12f}"
                )
            direct = metrics(examples, maps[method])[metric_name]
            if abs(direct - expected) > 1e-9:
                raise AssertionError(
                    f"2Wiki full-split parity failed for {method} "
                    f"{metric_name}: direct={direct:.12f}, expected={expected:.12f}"
                )


def main() -> None:
    started = time.perf_counter()
    graph_results = json.loads((ROOT / "results/graph_baselines.json").read_text())
    full_metrics = json.loads((ROOT / "results/full_journal_metrics.json").read_text())
    locked_params = graph_results["configuration"]["locked_params"]
    rm3_gamma = full_metrics["configuration"]["rm3"]["gamma_rm3"]

    examples, retrieval, annotations = load_split("2wiki", "dev_500")
    maps = method_maps(examples, retrieval, annotations, locked_params, rm3_gamma)

    gold_strata = {}
    for name, subset in gold_count_strata(examples).items():
        gold_strata[name] = {}
        for method, ranking in maps.items():
            gold_strata[name][method] = metrics(subset, ranking)
    assert_stratification_parity(examples, gold_strata, maps, full_metrics)

    query_length = {}
    for name, subset in tertiles(examples).items():
        query_length[name] = {method: metrics(subset, ranking) for method, ranking in maps.items()}
    entity = {}
    for name, subset in entity_strata(examples, annotations).items():
        entity[name] = {method: metrics(subset, ranking) for method, ranking in maps.items()}
    lexical = {}
    for name, subset in lexical_gap_strata(examples).items():
        lexical[name] = {method: metrics(subset, ranking) for method, ranking in maps.items()}

    ci = {}
    for split_name, subset in {
        "2-gold": gold_count_strata(examples)["2-gold"],
        ">2-gold": gold_count_strata(examples)[">2-gold"],
    }.items():
        deltas = []
        for ex in subset:
            gold = set(ex["gold_titles"])
            deltas.append(
                full_support_at_k(maps["two_hop_combined"][ex["id"]], gold, 2)
                - full_support_at_k(maps["first_stage"][ex["id"]], gold, 2)
            )
        ci[split_name] = bootstrap_ci(deltas)

    alpha_grid = (0.5, 0.7, 0.85, 1.0)
    alpha_scores = {}
    alpha_splits = {}
    for split_name in ("val_500", "heldout_500"):
        split_examples, split_retrieval, split_annotations = load_split(
            "hotpotqa", split_name
        )
        alpha_splits[split_name] = {
            str(alpha): evaluate_hybrid_alpha(
                split_examples, split_retrieval, split_annotations, alpha
            )
            for alpha in alpha_grid
        }
    alpha_scores = alpha_splits["val_500"]
    best_alpha = max(
        alpha_grid,
        key=lambda alpha: (
            alpha_scores[str(alpha)]["R@2_delta_vs_locked"],
            -alpha,
        ),
    )

    val_examples, val_retrieval, val_annotations = load_split(
        "hotpotqa", "val_500"
    )
    val_contexts = bge_contexts(val_examples, val_retrieval, val_annotations)
    hotpot_heldout, heldout_retrieval, heldout_annotations = load_split(
        "hotpotqa", "heldout_500"
    )
    wiki_contexts = bge_contexts(examples, retrieval, annotations)
    heldout_contexts = bge_contexts(
        hotpot_heldout, heldout_retrieval, heldout_annotations
    )

    # Shared-pool corpora are built over the complete HotpotQA set and the
    # complete available 2Wiki development set, matching the baseline setup.
    hotpot_full_examples, _, hotpot_full_annotations = hotpot_full()
    hotpot_shared_contexts = shared_pool_contexts(
        hotpot_full_examples, hotpot_full_annotations
    )
    wiki_shared_contexts = shared_pool_contexts(examples, annotations)
    shared_contexts = {
        "hotpotqa_shared_pool_K20": (
            hotpot_full_examples,
            hotpot_shared_contexts[20],
        ),
        "hotpotqa_shared_pool_K100": (
            hotpot_full_examples,
            hotpot_shared_contexts[100],
        ),
        "2wiki_shared_pool_K20": (
            examples,
            wiki_shared_contexts[20],
        ),
        "2wiki_shared_pool_K100": (
            examples,
            wiki_shared_contexts[100],
        ),
    }

    targets = {
        "hotpotqa_heldout_500": (hotpot_heldout, heldout_contexts),
        "2wiki_dev_500": (examples, wiki_contexts),
    }
    targets.update(shared_contexts)
    fixed_beta_comparisons = {}
    for target_name, (target_examples, contexts) in targets.items():
        fixed_beta_comparisons[target_name] = evaluate_adaptive_target(
            target_examples, contexts, c=0.0, rule="std"
        )

    adaptive = {}
    for rule in ("std", "range", "iqr"):
        grid_rows = []
        for c in ADAPTIVE_C_GRID:
            val_metrics = evaluate_adaptive_target(
                val_examples, val_contexts, c=c, rule=rule
            )["adaptive"]
            fixed_metrics = evaluate_adaptive_target(
                val_examples, val_contexts, c=0.0, rule=rule
            )["fixed_beta_0.15"]
            grid_rows.append({
                "c": c,
                "val_R@2": val_metrics["R@2"],
                "val_delta_vs_beta015": val_metrics["R@2"] - fixed_metrics["R@2"],
            })
        best_row = max(grid_rows, key=lambda row: (row["val_R@2"], -row["c"]))
        adaptive[rule] = {
            "c": best_row["c"],
            "val_R@2": best_row["val_R@2"],
            "val_delta_vs_beta015": best_row["val_delta_vs_beta015"],
            "c_grid": grid_rows,
            "targets": {
                target_name: evaluate_adaptive_target(
                    target_examples, contexts, c=best_row["c"], rule=rule
                )
                for target_name, (target_examples, contexts) in targets.items()
            },
        }

    result = {
        "configuration": {
            "n_boot": 10000,
            "seed": 42,
            "hybrid_alpha_grid": list(alpha_grid),
            "hybrid_seed_k": 2,
            "hybrid_locked_beta": LOCKED_BETA,
            "adaptive_rules": ["std", "range", "iqr"],
            "adaptive_c_grid": list(ADAPTIVE_C_GRID),
            "adaptive_selection_split": "HotpotQA val_500",
            "adaptive_score_scope": "top-K candidate scores",
            "best_alpha": best_alpha,
            "seed_weighted_locked_parameters": {
                "beta": locked_params["seed_beta"],
                "w2": locked_params["w2"],
            },
        },
        "2wiki_gold_count_strata": gold_strata,
        "2wiki_query_length_strata": query_length,
        "2wiki_entity_count_strata": entity,
        "2wiki_hop2_lexical_gap_strata": lexical,
        "paired_bootstrap_two_hop_minus_first_stage_fs2": ci,
        "hybrid_seed_selection": {
            "val_500": alpha_splits["val_500"],
            "heldout_500": alpha_splits["heldout_500"],
        },
        "adaptive_beta": adaptive,
        "fixed_beta_controls": {
            "fixed_beta_0.15": 0.15,
            "fixed_beta_0.30": 0.30,
            "targets": fixed_beta_comparisons,
        },
    }
    timing = {"elapsed_seconds": time.perf_counter()-started, "n_boot": 10000}
    (ROOT/"results").mkdir(exist_ok=True)
    (ROOT/"results/stratification_and_hybrid.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    (ROOT/"results/stratification_and_hybrid_timing.json").write_text(json.dumps(timing, indent=2, sort_keys=True)+"\n")
    md = [
        "# Stratification and Hybrid-Seed Results",
        "",
        "## 2Wiki gold-count strata",
        "",
        "Values are computed with the locked ranking implementations and parameters. "
        "Stratum-weighted R@2, R@5, and FS@2 are asserted against "
        "`full_journal_metrics.json` for all six methods (tolerance `1e-9`).",
    ]
    for name, rows in gold_strata.items():
        md += ["", f"### {name}", "", "| Method | R@2 | R@5 | FS@2 | FS@4 |",
               "|---|---:|---:|---:|---:|"]
        for method in METHODS:
            row = rows[method]
            md.append(
                f"| {method} | {row['R@2']:.4f} | {row['R@5']:.4f} "
                f"| {row['FS@2']:.4f} | {row['FS@4']:.4f} |"
            )
    md += [
        "",
        "## Hybrid alpha identity and displacement",
        "",
        "Hybrid reranking uses original raw BGE scores and locked `beta=0.15`; "
        "alpha=1.0 is asserted to match pure-BGE seeds and the locked two-hop ranking.",
        "",
        "| Split | Alpha | W/L/T vs locked | Exact identity queries | Distractor-bridge displacement |",
        "|---|---:|---:|---:|---:|",
    ]
    for split_name, rows in alpha_splits.items():
        for alpha, row in rows.items():
            md.append(
                f"| HotpotQA {split_name} | {alpha} | "
                f"{row['wins']}/{row['losses']}/{row['ties']} | "
                f"{row['identity_queries']} | {row['distractor_bridge_displacement']} |"
            )
    md += [
        "",
        "## Adaptive beta cross-pool evaluation",
        "",
        "Each rule's `c` is selected on HotpotQA `val_500` by R@2. "
        "Scale statistics are computed over only the top-K candidate scores; "
        "every target is reported beside fixed `beta=0.15` and `beta=0.30` controls.",
        "",
        "| Target | Method | Beta / c | R@2 | R@5 | FS@2 | FS@4 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for target_name, methods in fixed_beta_comparisons.items():
        for method in ("fixed_beta_0.15", "fixed_beta_0.30"):
            row = methods[method]
            md.append(
                f"| {target_name} | {method} | {method[-4:]} | "
                f"{row['R@2']:.4f} | {row['R@5']:.4f} | "
                f"{row['FS@2']:.4f} | {row['FS@4']:.4f} |"
            )
        for rule, rule_result in adaptive.items():
            row = rule_result["targets"][target_name]["adaptive"]
            md.append(
                f"| {target_name} | adaptive-{rule} | "
                f"c={rule_result['c']} | {row['R@2']:.4f} | "
                f"{row['R@5']:.4f} | {row['FS@2']:.4f} | {row['FS@4']:.4f} |"
            )
    md += ["", "### Validation c grid", ""]
    for rule, rule_result in adaptive.items():
        md += [
            f"#### {rule}: selected c={rule_result['c']}",
            "",
            "| c | val R@2 | Delta vs fixed beta=0.15 |",
            "|---:|---:|---:|",
        ]
        md.extend(
            f"| {row['c']} | {row['val_R@2']:.4f} | "
            f"{row['val_delta_vs_beta015']:+.4f} |"
            for row in rule_result["c_grid"]
        )
        md.append("")
    (ROOT/"results/stratification_and_hybrid.md").write_text("\n".join(md)+"\n")
    tex_rows = []
    for name, rows in gold_strata.items():
        for method in METHODS:
            r = rows[method]
            tex_rows.append(
                f"{name} & {method} & {r['R@2']:.4f} & {r['R@5']:.4f} "
                f"& {r['FS@2']:.4f} & {r['FS@4']:.4f} \\\\"
            )
    tex = "\\begin{table}[t]\n\\centering\n\\small\n\\caption{Stratification and hybrid-seed diagnostics.}\n\\label{tab:stratification}\n\\begin{tabular}{llrrrr}\n\\toprule\nGold stratum & Method & R@2 & R@5 & FS@2 & FS@4 \\\\\n\\midrule\n"+"\n".join(tex_rows)+"\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    adaptive_tex_rows = []
    for target_name, methods in fixed_beta_comparisons.items():
        beta015 = methods["fixed_beta_0.15"]["R@2"]
        beta030 = methods["fixed_beta_0.30"]["R@2"]
        adaptive_values = [
            adaptive[rule]["targets"][target_name]["adaptive"]["R@2"]
            for rule in ("std", "range", "iqr")
        ]
        adaptive_tex_rows.append(
            f"{target_name.replace('_', ' ')} & "
            + " & ".join(
                f"{value:.4f}"
                for value in [beta015, beta030, *adaptive_values]
            )
            + " \\\\"
        )
    tex += (
        "\\begin{table}[t]\n\\centering\n\\small\n"
        "\\caption{Cross-pool adaptive-beta R@2 with fixed-beta controls.}\n"
        "\\label{tab:adaptive-beta-cross-pool}\n"
        "\\begin{tabular}{lrrrrr}\n\\toprule\n"
        "Target & Fixed $\\beta=0.15$ & Fixed $\\beta=0.30$ & Adaptive std & "
        "Adaptive range & Adaptive IQR \\\\\n\\midrule\n"
        + "\n".join(adaptive_tex_rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (ROOT/"results/stratification_and_hybrid.tex").write_text(tex)
    (ROOT/"paper/tables/tab_stratification.tex").write_text(tex)
    print(json.dumps({
        "gold_strata": gold_strata,
        "hybrid_seed_selection": alpha_splits,
        "adaptive_beta": adaptive,
    }, indent=2))


if __name__ == "__main__":
    main()
