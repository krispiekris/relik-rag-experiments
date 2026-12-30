"""CPU-only BM25 and lexical-dense retrieval baselines."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TOKEN_RE = re.compile(r"[a-z0-9]+")
TOP_KS = (2, 5, 20)
LINEAR_WEIGHTS = tuple(i / 10 for i in range(11))
BETAS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
BM25_K1 = 1.5
BM25_B = 0.75
RRF_K = 60
LOCKED_TWO_HOP_BETA = 0.150
SEED_K = 2


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def normalize(text: str) -> str:
    return " ".join(str(text).casefold().split())


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def passage_text(document: dict[str, Any]) -> str:
    text = document.get("text")
    if isinstance(text, str):
        return text
    sentences = document.get("sentences")
    if isinstance(sentences, list):
        return " ".join(str(sentence) for sentence in sentences)
    if text is None:
        return ""
    raise TypeError(f"Expected passage text or sentences, got {type(text).__name__}")


class BM25OkapiFallback:
    """Deterministic BM25Okapi scorer with an inverted index."""

    def __init__(
        self, documents: list[str], k1: float = BM25_K1, b: float = BM25_B
    ) -> None:
        self.k1 = k1
        self.b = b
        self.num_documents = len(documents)
        self.lengths: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_freq: Counter[str] = Counter()
        for doc_id, text in enumerate(documents):
            frequencies = Counter(tokenize(text))
            self.lengths.append(sum(frequencies.values()))
            for token, frequency in frequencies.items():
                self.postings[token].append((doc_id, frequency))

        self.average_length = (
            sum(self.lengths) / self.num_documents if self.num_documents else 0.0
        )
        raw_idfs = {
            token: math.log(self.num_documents - len(postings) + 0.5)
            - math.log(len(postings) + 0.5)
            for token, postings in self.postings.items()
        }
        average_idf = (
            sum(raw_idfs.values()) / len(raw_idfs) if raw_idfs else 0.0
        )
        self.idf = {
            token: (0.25 * average_idf if value < 0 else value)
            for token, value in raw_idfs.items()
        }

    def get_scores(self, query: str | list[str]) -> list[float]:
        scores = [0.0] * self.num_documents
        if not self.num_documents or not self.average_length:
            return scores
        query_tokens = tokenize(query) if isinstance(query, str) else query
        for token in query_tokens:
            idf = self.idf.get(token)
            if idf is None:
                continue
            for doc_id, term_frequency in self.postings[token]:
                length_norm = self.k1 * (
                    1 - self.b + self.b * self.lengths[doc_id] / self.average_length
                )
                scores[doc_id] += (
                    idf
                    * term_frequency
                    * (self.k1 + 1)
                    / (term_frequency + length_norm)
                )
        return scores


def make_bm25(documents: list[str]) -> Any:
    try:
        from rank_bm25 import BM25Okapi
    except ImportError:
        return BM25OkapiFallback(documents)
    return BM25Okapi([tokenize(document) for document in documents], k1=BM25_K1, b=BM25_B)


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if high == low:
        return [0.0] * len(values)
    return [(value - low) / (high - low) for value in values]


def recall_at_k(ranking: list[str], gold_titles: set[str], k: int) -> float:
    return len(set(ranking[:k]) & gold_titles) / len(gold_titles) if gold_titles else 0.0


def metric_row(rankings: list[list[str]], examples: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        f"recall@{k}": sum(
            recall_at_k(ranking, set(example["gold_titles"]), k)
            for ranking, example in zip(rankings, examples)
        )
        / len(examples)
        for k in TOP_KS
    }


def validate_and_prepare(
    *,
    dataset_path: Path,
    retrieval_path: Path,
    annotations_path: Path,
    target_ids: list[str],
    dataset_name: str,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    dataset = load_json(dataset_path)["examples"]
    retrieval = load_json(retrieval_path)["results"]
    annotations = load_json(annotations_path)
    dataset_by_id = {row["id"]: row for row in dataset}
    retrieval_by_id = {row["id"]: row for row in retrieval}

    missing_dataset = sorted(set(target_ids) - set(dataset_by_id))
    missing_retrieval = sorted(set(target_ids) - set(retrieval_by_id))
    missing_annotations = sorted(set(target_ids) - set(annotations))
    if missing_dataset or missing_retrieval or missing_annotations:
        raise ValueError(
            f"{dataset_name}: target ID mismatch: "
            f"dataset={missing_dataset[:5]}, retrieval={missing_retrieval[:5]}, "
            f"annotations={missing_annotations[:5]}"
        )

    examples = [dataset_by_id[qid] for qid in target_ids]
    for example in examples:
        qid = example["id"]
        if retrieval_by_id[qid]["question"] != example["question"]:
            raise ValueError(f"{dataset_name}: question mismatch for ID {qid}")
        if annotations[qid]["question"] != example["question"]:
            raise ValueError(f"{dataset_name}: annotation question mismatch for ID {qid}")

        local_titles = {doc["title"] for doc in example["documents"]}
        ranked_titles = set(retrieval_by_id[qid]["semantic_ranking"])
        if ranked_titles - local_titles:
            raise ValueError(
                f"{dataset_name}: missing local passage text for ID {qid}: "
                f"{sorted(ranked_titles - local_titles)[:5]}"
            )
    return examples, retrieval_by_id, annotations


def per_question_candidate_docs(
    example: dict[str, Any], retrieval_row: dict[str, Any]
) -> list[dict[str, str]]:
    documents = {doc["title"]: doc for doc in example["documents"]}
    return [
        {"title": title, "text": passage_text(documents[title])}
        for title in retrieval_row["semantic_ranking"]
    ]


def rrf_ranking(
    candidates: list[dict[str, str]], bm25_scores: list[float], k: int = RRF_K
) -> list[str]:
    bm25_order = sorted(range(len(candidates)), key=lambda idx: (-bm25_scores[idx], idx))
    bm25_rank = {doc_idx: rank for rank, doc_idx in enumerate(bm25_order, 1)}
    return [
        candidates[idx]["title"]
        for idx in sorted(
            range(len(candidates)),
            key=lambda doc_idx: (
                -(
                    1 / (k + bm25_rank[doc_idx])
                    + 1 / (k + doc_idx + 1)
                ),
                doc_idx,
            ),
        )
    ]


def combined_ranking(
    titles: list[str],
    scores: list[float],
    annotation: dict[str, Any],
    *,
    seed_k: int,
    beta: float,
) -> list[str]:
    seed_titles = titles[:seed_k]
    seed_set = set(seed_titles)
    bridge_entities = {
        normalize(entity)
        for title in seed_titles
        for entity in annotation["document_entities"].get(title, [])
    }
    query_entities = {normalize(entity) for entity in annotation["query_entities"]}
    return [
        titles[idx]
        for idx in sorted(
            range(len(titles)),
            key=lambda idx: (
                -(scores[idx] + beta * int(
                    normalize(titles[idx]) in query_entities
                    or (
                        titles[idx] not in seed_set
                        and normalize(titles[idx]) in bridge_entities
                    )
                )),
                idx,
            ),
        )
    ]


def ranked_candidate_scores(
    candidates: list[dict[str, str]], query: str
) -> list[float]:
    scorer = make_bm25(
        [f"{candidate['title']} {candidate['text']}" for candidate in candidates]
    )
    return list(scorer.get_scores(tokenize(query)))


def evaluate_candidate_pools(
    examples: list[dict[str, Any]],
    retrieval_by_id: dict[str, dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
    locked_weight: float | None = None,
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    prepared = []
    for example in examples:
        retrieval_row = retrieval_by_id[example["id"]]
        candidates = per_question_candidate_docs(example, retrieval_row)
        bm25_scores = ranked_candidate_scores(candidates, example["question"])
        bge_scores = [float(retrieval_row["semantic_scores"][doc["title"]]) for doc in candidates]
        prepared.append(
            (
                example,
                retrieval_row,
                annotations[example["id"]],
                candidates,
                bm25_scores,
                bge_scores,
            )
        )

    linear_weight_metrics: dict[float, dict[str, Any]] = {}
    if locked_weight is None:
        tune_count = min(500, len(prepared))
        for weight in LINEAR_WEIGHTS:
            rankings = []
            for _, _, _, candidates, lexical, semantic in prepared[:tune_count]:
                lexical_norm = minmax(lexical)
                semantic_norm = minmax(semantic)
                rankings.append(
                    [
                        candidates[idx]["title"]
                        for idx in sorted(
                            range(len(candidates)),
                            key=lambda idx: (
                                -(
                                    (1 - weight) * lexical_norm[idx]
                                    + weight * semantic_norm[idx]
                                ),
                                idx,
                            ),
                        )
                    ]
                )
            linear_weight_metrics[weight] = metric_row(
                rankings, examples[:tune_count]
            )

    best_weight = locked_weight
    if best_weight is None:
        best_weight = max(
            LINEAR_WEIGHTS,
            key=lambda weight: linear_weight_metrics[weight]["recall@2"],
        )
    splits = {}
    for split_name, start, end in split_slices(len(examples)):
        subset = examples[start:end]
        pool = prepared[start:end]
        rankings_by_method: dict[str, list[list[str]]] = {
            "bge": [row[1]["semantic_ranking"] for row in pool],
            "locked_two_hop_combined": [
                combined_ranking(
                    row[1]["semantic_ranking"],
                    [float(row[1]["semantic_scores"][title]) for title in row[1]["semantic_ranking"]],
                    row[2],
                    seed_k=SEED_K,
                    beta=LOCKED_TWO_HOP_BETA,
                )
                for row in pool
            ],
            "bm25_only": [],
            "bm25_plus_bge_rrf": [],
            "bm25_plus_bge_linear": [],
        }
        for _, _, _, candidates, lexical, semantic in pool:
            titles = [candidate["title"] for candidate in candidates]
            lexical_norm = minmax(lexical)
            semantic_norm = minmax(semantic)
            rankings_by_method["bm25_only"].append(
                [titles[idx] for idx in sorted(range(len(titles)), key=lambda idx: (-lexical[idx], idx))]
            )
            rankings_by_method["bm25_plus_bge_rrf"].append(rrf_ranking(candidates, lexical))
            rankings_by_method["bm25_plus_bge_linear"].append(
                [
                    titles[idx]
                    for idx in sorted(
                        range(len(titles)),
                        key=lambda idx: (
                            -((1 - best_weight) * lexical_norm[idx] + best_weight * semantic_norm[idx]),
                            idx,
                        ),
                    )
                ]
            )
        splits[split_name] = {
            "num_examples": len(subset),
            "metrics": {
                method: metric_row(rankings, subset)
                for method, rankings in rankings_by_method.items()
            },
        }

    title_diagnostic = None
    if locked_weight is None:
        lexical_rankings = []
        val_pool = prepared[: min(500, len(prepared))]
        for example, _, _, candidates, _, _ in val_pool:
            text_only = make_bm25([candidate["text"] for candidate in candidates]).get_scores(
                tokenize(example["question"])
            )
            lexical_rankings.append(
                [
                    candidates[idx]["title"]
                    for idx in sorted(
                        range(len(candidates)), key=lambda idx: (-text_only[idx], idx)
                    )
                ]
            )
        title_diagnostic = {
            "num_examples": len(val_pool),
            "title_plus_text": metric_row(
                [
                    [
                        row[3][idx]["title"]
                        for idx in sorted(
                            range(len(row[3])), key=lambda idx: (-row[4][idx], idx)
                        )
                    ]
                    for row in val_pool
                ],
                [row[0] for row in val_pool],
            ),
            "text_only": metric_row(lexical_rankings, [row[0] for row in val_pool]),
        }
    result = {
        "locked_linear_bge_weight": best_weight,
        "candidate_pool_size": len(prepared[0][3]) if prepared else 0,
        "splits": splits,
    }
    if title_diagnostic is not None:
        result["hotpotqa_val_500_text_only_diagnostic"] = title_diagnostic
    if locked_weight is None:
        result["linear_weight_tuning_val_500"] = {
            "selection_metric": "recall@2",
            "scores": {
                f"{weight:.1f}": metrics
                for weight, metrics in linear_weight_metrics.items()
            },
        }
    else:
        result["linear_weight_locked_from"] = "HotpotQA val_500"
    return result, time.perf_counter() - started


def split_slices(num_examples: int) -> list[tuple[str, int, int]]:
    if num_examples == 1000:
        return [("val_500", 0, 500), ("heldout_500", 500, 1000), ("full_1000", 0, 1000)]
    return [("dev_500", 0, num_examples)]


def build_entity_lookup(
    annotations: dict[str, dict[str, Any]]
) -> dict[str, set[str]]:
    lookup: dict[str, set[str]] = defaultdict(set)
    for annotation in annotations.values():
        for title, entities in annotation["document_entities"].items():
            lookup[normalize(title)].update(normalize(entity) for entity in entities)
    return lookup


def unique_corpus(
    examples: list[dict[str, Any]],
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    corpus = []
    exact_pairs: set[tuple[str, str]] = set()
    normalized_title_texts: dict[str, set[str]] = defaultdict(set)
    raw_count = 0
    for example in examples:
        for document in example["documents"]:
            raw_count += 1
            title = str(document["title"])
            text = passage_text(document)
            exact = (title, text)
            normalized_title_texts[normalize(title)].add(text)
            if exact in exact_pairs:
                continue
            exact_pairs.add(exact)
            corpus.append({"title": title, "text": text})
    collision_titles = {
        title: len(texts)
        for title, texts in normalized_title_texts.items()
        if len(texts) > 1
    }
    return corpus, {
        "raw_passage_count": raw_count,
        "unique_title_text_pairs": len(corpus),
        "unique_normalized_titles": len(normalized_title_texts),
        "same_normalized_title_different_text_collision_count": len(collision_titles),
        "collision_examples": [
            {"normalized_title": title, "distinct_texts": count}
            for title, count in sorted(collision_titles.items())[:20]
        ],
    }


def evaluate_shared_pool(
    examples: list[dict[str, Any]],
    retrieval_by_id: dict[str, dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
    locked_beta: float | None = None,
) -> tuple[dict[str, Any], float]:
    started = time.perf_counter()
    corpus, corpus_stats = unique_corpus(examples)
    lexical_documents = [f"{document['title']} {document['text']}" for document in corpus]
    scorer = make_bm25(lexical_documents)
    title_lookup = build_entity_lookup(annotations)
    corpus_titles = {normalize(document["title"]) for document in corpus}
    covered_titles = corpus_titles & title_lookup.keys()
    covered_passages = sum(
        normalize(document["title"]) in title_lookup for document in corpus
    )

    per_query = []
    for example in examples:
        scores = list(scorer.get_scores(tokenize(example["question"])))
        top_indices = sorted(range(len(corpus)), key=lambda idx: (-scores[idx], idx))[:20]
        top_docs = [corpus[idx] for idx in top_indices]
        top_scores = [scores[idx] for idx in top_indices]
        normalized_scores = minmax(top_scores)
        titles = [document["title"] for document in top_docs]
        annotation = annotations[example["id"]]

        bm25_top20 = titles
        reranked_beta_grid = (
            {
                beta: combined_ranking(
                    titles, normalized_scores, annotation, seed_k=SEED_K, beta=beta
                )
                for beta in BETAS
            }
            if locked_beta is None
            else {}
        )
        per_query.append(
            {
                "example": example,
                "bm25": bm25_top20,
                "normalized_scores": normalized_scores,
                "beta_grid": reranked_beta_grid,
                "bge": retrieval_by_id[example["id"]]["semantic_ranking"],
            }
        )

    beta_tuning = {}
    if locked_beta is None:
        val_count = min(500, len(examples))
        for beta in BETAS:
            rankings = [row["beta_grid"][beta] for row in per_query[:val_count]]
            beta_tuning[beta] = metric_row(rankings, examples[:val_count])
        best_beta = max(BETAS, key=lambda beta: beta_tuning[beta]["recall@2"])
    else:
        best_beta = locked_beta

    splits = {}
    for split_name, start, end in split_slices(len(examples)):
        subset = examples[start:end]
        pool = per_query[start:end]
        reranked = [
            row["beta_grid"][best_beta]
            if locked_beta is None
            else combined_ranking(
                row["bm25"],
                row["normalized_scores"],
                annotations[row["example"]["id"]],
                seed_k=SEED_K,
                beta=best_beta,
            )
            for row in pool
        ]
        methods = {
            "bm25_shared_pool_top20": [row["bm25"] for row in pool],
            "combined_two_hop_locked_beta": reranked,
            "bge_per_question_reference": [row["bge"] for row in pool],
        }
        splits[split_name] = {
            "num_examples": len(subset),
            "metrics": {
                method: {
                    f"recall@{k}": sum(
                        recall_at_k(ranking, set(example["gold_titles"]), k)
                        for ranking, example in zip(rankings, subset)
                    )
                    / len(subset)
                    for k in TOP_KS
                }
                for method, rankings in methods.items()
            },
        }

    result = {
        "status": "ok",
        "corpus": corpus_stats,
        "entity_lookup_coverage": {
            "unique_normalized_title_coverage": len(covered_titles) / len(corpus_titles)
            if corpus_titles
            else 0.0,
            "unique_normalized_titles_covered": len(covered_titles),
            "unique_normalized_titles_total": len(corpus_titles),
            "passage_coverage": covered_passages / len(corpus) if corpus else 0.0,
            "passages_covered": covered_passages,
            "passages_total": len(corpus),
        },
        "locked_beta": best_beta,
        "splits": splits,
    }
    if locked_beta is None:
        result["beta_tuning_val_500"] = {
            "selection_metric": "recall@2",
            "scores": {f"{beta:.2f}": beta_tuning[beta] for beta in BETAS},
        }
    else:
        result["beta_locked_from"] = "HotpotQA val_500"
    return result, time.perf_counter() - started


def run_dataset(
    examples: list[dict[str, Any]],
    retrieval_by_id: dict[str, dict[str, Any]],
    annotations: dict[str, dict[str, Any]],
    *,
    locked_weight: float | None = None,
    locked_beta: float | None = None,
) -> dict[str, Any]:
    candidate_result, candidate_seconds = evaluate_candidate_pools(
        examples, retrieval_by_id, annotations, locked_weight=locked_weight
    )
    shared_result, shared_seconds = evaluate_shared_pool(
        examples, retrieval_by_id, annotations, locked_beta=locked_beta
    )
    return {
        "candidate_pool_10": candidate_result,
        "shared_pool_top20": shared_result,
        "runtimes_seconds": {
            "experiment_a_candidate_pools": candidate_seconds,
            "experiment_b_shared_pool_and_reranking": shared_seconds,
            "total": candidate_seconds + shared_seconds,
        },
    }


def print_experiment_a(results: dict[str, Any]) -> None:
    print("\n### Experiment A — per-question 10-doc pools")
    print("| Dataset / split | Method | R@2 | R@5 |")
    print("|---|---|---:|---:|")
    for dataset_name, dataset in results.items():
        section = dataset["candidate_pool_10"]
        for split_name, split in section["splits"].items():
            for method, metrics in split["metrics"].items():
                print(
                    f"| {dataset_name} / {split_name} | {method} "
                    f"| {metrics['recall@2']:.4f} | {metrics['recall@5']:.4f} |"
                )
    print("\n| HotpotQA val_500 text diagnostic | R@2 | R@5 |")
    print("|---|---:|---:|")
    diagnostic = results["hotpotqa"]["candidate_pool_10"][
        "hotpotqa_val_500_text_only_diagnostic"
    ]
    for method in ("title_plus_text", "text_only"):
        print(
            f"| {method} | {diagnostic[method]['recall@2']:.4f} "
            f"| {diagnostic[method]['recall@5']:.4f} |"
        )


def print_experiment_b(results: dict[str, Any]) -> None:
    print("\n### Experiment B — shared pool top-20 and 2-hop reranking")
    print("| Dataset / split | Method | R@2 | R@5 | R@20 |")
    print("|---|---|---:|---:|---:|")
    for dataset_name, dataset in results.items():
        section = dataset["shared_pool_top20"]
        if section["status"] != "ok":
            print(f"| {dataset_name} | {section['status']} | — | — | — |")
            continue
        for split_name, split in section["splits"].items():
            for method in ("bm25_shared_pool_top20", "combined_two_hop_locked_beta"):
                metrics = split["metrics"][method]
                print(
                    f"| {dataset_name} / {split_name} | {method} "
                    f"| {metrics['recall@2']:.4f} | {metrics['recall@5']:.4f} "
                    f"| {metrics['recall@20']:.4f} |"
                )


def main() -> None:
    started = time.perf_counter()
    hotpot_ids = [
        example["id"]
        for example in load_json(ROOT / "data/hotpotqa_validation_1000.json")["examples"]
    ]
    hotpot_examples, hotpot_retrieval, hotpot_annotations = validate_and_prepare(
        dataset_path=ROOT / "data/hotpotqa_validation_1000.json",
        retrieval_path=ROOT / "results/retrieval_1000.json",
        annotations_path=ROOT / "data/relik_annotations_1000.json",
        target_ids=hotpot_ids,
        dataset_name="hotpotqa",
    )
    manifest = load_json(ROOT / "data/2wiki_dev_500_manifest.json")
    wiki_ids = manifest["ids"]
    wiki_examples, wiki_retrieval, wiki_annotations = validate_and_prepare(
        dataset_path=ROOT / "data/2wiki_dev_1000.json",
        retrieval_path=ROOT / "results/2wiki_retrieval_dev500_alpha_0.10.json",
        annotations_path=ROOT / "data/2wiki_relik_annotations_1000.json",
        target_ids=wiki_ids,
        dataset_name="2wiki",
    )

    available_rank_bm25 = False
    try:
        import rank_bm25  # noqa: F401

        available_rank_bm25 = True
    except ImportError:
        pass

    hotpot = run_dataset(hotpot_examples, hotpot_retrieval, hotpot_annotations)
    wiki = run_dataset(
        wiki_examples,
        wiki_retrieval,
        wiki_annotations,
        locked_weight=hotpot["candidate_pool_10"]["locked_linear_bge_weight"],
        locked_beta=hotpot["shared_pool_top20"]["locked_beta"],
    )
    results = {"hotpotqa": hotpot, "2wiki": wiki}
    output = {
        "configuration": {
            "cpu_only": True,
            "bm25_implementation": (
                "rank_bm25.BM25Okapi" if available_rank_bm25 else "in_script_fallback"
            ),
            "bm25_k1": BM25_K1,
            "bm25_b": BM25_B,
            "tokenization": "re.findall(r'[a-z0-9]+', text.casefold())",
            "primary_representation": "title + text",
            "linear_weight_grid": list(LINEAR_WEIGHTS),
            "linear_weight_selection": "HotpotQA val_500 R@2, then locked",
            "rrf_k": RRF_K,
            "shared_pool_beta_grid": list(BETAS),
            "shared_pool_beta_selection": "HotpotQA val_500 R@2, then locked",
            "seed_k": SEED_K,
            "locked_two_hop_comparison_beta": LOCKED_TWO_HOP_BETA,
            "id_alignment": {
                "hotpotqa_target_ids": len(hotpot_ids),
                "hotpotqa_missing_dataset_retrieval_annotation_ids": 0,
                "2wiki_dev500_target_ids": len(wiki_ids),
                "2wiki_missing_dataset_retrieval_annotation_ids": 0,
            },
        },
        "datasets": results,
        "runtime_seconds": time.perf_counter() - started,
    }
    output_path = ROOT / "results/bm25_baselines.json"
    output_path.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print_experiment_a(results)
    print_experiment_b(results)
    print(f"\nSaved: {output_path.relative_to(ROOT)}")
    print(f"BM25 backend: {output['configuration']['bm25_implementation']}")
    print(f"Total runtime: {output['runtime_seconds']:.2f}s")


if __name__ == "__main__":
    main()
