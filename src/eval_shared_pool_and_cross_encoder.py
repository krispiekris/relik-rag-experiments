"""Compare BGE retrieval, ReLiK entity reranking, and a neural cross-encoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import resource
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Protocol


ROOT = Path(__file__).resolve().parents[1]
TOKEN_RE = re.compile(r"[a-z0-9]+")
METHODS = (
    "bge_dense",
    "two_hop_relik_combined",
    "cross_encoder",
    "cross_encoder_plus_two_hop",
)


class EmbeddingBackend(Protocol):
    def embed_documents(self, texts: list[str]) -> list[Any]: ...

    def embed_query(self, text: str) -> Any: ...


class CrossEncoderBackend(Protocol):
    def score(self, question: str, passages: list[str]) -> list[float]: ...


def norm(text: str) -> str:
    return " ".join(text.casefold().split())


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


def default_dataset_path(dataset: str) -> Path:
    if dataset == "hotpotqa":
        return ROOT / "data/hotpotqa_validation_1000.json"
    return ROOT / "data/2wiki_dev_1000.json"


def default_annotations_path(dataset: str) -> Path:
    filename = (
        "relik_annotations_1000.json"
        if dataset == "hotpotqa"
        else "2wiki_relik_annotations_1000.json"
    )
    return ROOT / "data" / filename


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate shared-pool/per-question BGE and neural reranking."
    )
    parser.add_argument("--dataset", choices=("hotpotqa", "2wiki"), default="hotpotqa")
    parser.add_argument("--dataset-path", type=Path, default=None)
    parser.add_argument("--annotations-path", type=Path, default=None)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/shared_pool_cross_encoder.json"
    )
    parser.add_argument("--pool-mode", choices=("shared", "per_question"), default="shared")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--bge-model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--reranker-model", default="BAAI/bge-reranker-large")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--seed-k", type=int, default=2)
    parser.add_argument("--beta", type=float, default=0.150)
    parser.add_argument("--beta-grid", type=float, nargs="+", default=None)
    parser.add_argument("--val-split-size", type=int, default=500)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--save-rankings", action="store_true")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if args.seed_k < 1:
        parser.error("--seed-k must be positive.")
    if args.val_split_size < 1:
        parser.error("--val-split-size must be positive.")
    if args.max_queries is not None and args.max_queries < 1:
        parser.error("--max-queries must be positive.")
    return args


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


def hashed_vector(text: str) -> dict[int, float]:
    vector: dict[int, float] = defaultdict(float)
    for token in tokenize(text):
        bucket = int.from_bytes(
            hashlib.blake2b(token.encode(), digest_size=4).digest(), "big"
        )
        vector[bucket] += 1.0
    return dict(vector)


class MockEmbedding:
    def embed_documents(self, texts: list[str]) -> list[dict[int, float]]:
        return [hashed_vector(text) for text in texts]

    def embed_query(self, text: str) -> dict[int, float]:
        return hashed_vector(text)


class MockCrossEncoder:
    def score(self, question: str, passages: list[str]) -> list[float]:
        query_tokens = set(tokenize(question))
        scores = []
        for passage in passages:
            passage_tokens = set(tokenize(passage))
            scores.append(
                len(query_tokens & passage_tokens) / len(query_tokens)
                if query_tokens
                else 0.0
            )
        return scores


class HuggingFaceEmbeddingBackend:
    def __init__(self, model_name: str, device: str, batch_size: int) -> None:
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding

        self.model = HuggingFaceEmbedding(
            model_name=model_name,
            device=device,
            embed_batch_size=batch_size,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.get_text_embedding_batch(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.model.get_query_embedding(text)


class TransformersCrossEncoder:
    def __init__(self, model_name: str, device: str, batch_size: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()

    def score(self, question: str, passages: list[str]) -> list[float]:
        scores: list[float] = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start : start + self.batch_size]
            encoded = self.tokenizer(
                [question] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self.torch.inference_mode():
                logits = self.model(**encoded).logits.reshape(len(batch), -1)[:, 0]
            scores.extend(float(value) for value in logits.detach().cpu().tolist())
        return scores


def cosine(left: Any, right: Any) -> float:
    if isinstance(left, dict) and isinstance(right, dict):
        dot = sum(value * right.get(key, 0.0) for key, value in left.items())
        left_norm = math.sqrt(sum(value * value for value in left.values()))
        right_norm = math.sqrt(sum(value * value for value in right.values()))
    else:
        dot = sum(a * b for a, b in zip(left, right))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def cosine_scores(query: Any, vectors: list[Any]) -> list[float]:
    if isinstance(query, dict):
        return [cosine(query, vector) for vector in vectors]
    import numpy as np

    matrix = np.asarray(vectors, dtype=np.float32)
    query_vector = np.asarray(query, dtype=np.float32)
    denominator = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vector)
    scores = matrix @ query_vector
    return np.divide(
        scores, denominator, out=np.zeros_like(scores), where=denominator != 0
    ).tolist()


def minmax(values: list[float]) -> list[float]:
    if not values:
        return []
    low, high = min(values), max(values)
    if low == high:
        return [0.0] * len(values)
    return [(value - low) / (high - low) for value in values]


def make_entity_lookup(
    examples: list[dict[str, Any]], annotations: dict[str, Any]
) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
    entity_lookup: dict[str, set[str]] = defaultdict(set)
    query_entities: dict[str, set[str]] = {}
    for example in examples:
        annotation = annotations.get(example["id"], {})
        query_entities[example["id"]] = {
            norm(entity) for entity in annotation.get("query_entities", [])
        }
        for title, entities in annotation.get("document_entities", {}).items():
            entity_lookup[norm(title)].update(norm(entity) for entity in entities)
    return dict(entity_lookup), query_entities


def combined_ranking(
    candidates: list[dict[str, Any]],
    scores: list[float],
    query_entities: set[str],
    entity_lookup: dict[str, set[str]],
    *,
    seed_k: int,
    beta: float,
) -> list[int]:
    scores = combined_scores(
        candidates,
        scores,
        query_entities,
        entity_lookup,
        seed_k=seed_k,
        beta=beta,
    )
    return sorted(range(len(candidates)), key=lambda index: (-scores[index], index))


def combined_scores(
    candidates: list[dict[str, Any]],
    scores: list[float],
    query_entities: set[str],
    entity_lookup: dict[str, set[str]],
    *,
    seed_k: int,
    beta: float,
) -> list[float]:
    seed_titles = [candidate["title"] for candidate in candidates[:seed_k]]
    seed_set = set(seed_titles)
    bridge_entities = {
        entity
        for title in seed_titles
        for entity in entity_lookup.get(norm(title), set())
    }
    return [
        scores[index]
        + beta
        * int(
            norm(candidates[index]["title"]) in query_entities
            or (
                candidates[index]["title"] not in seed_set
                and norm(candidates[index]["title"]) in bridge_entities
            )
        )
        for index in range(len(candidates))
    ]


def rank_indices(scores: list[float]) -> list[int]:
    return sorted(range(len(scores)), key=lambda index: (-scores[index], index))


def title_ranking(candidates: list[dict[str, Any]], indices: list[int]) -> list[str]:
    titles: list[str] = []
    seen: set[str] = set()
    for index in indices:
        title = candidates[index]["title"]
        if title not in seen:
            titles.append(title)
            seen.add(title)
    return titles


def recall_at_k(ranking: list[str], gold_titles: set[str], k: int) -> float:
    return len(set(ranking[:k]) & gold_titles) / len(gold_titles) if gold_titles else 0.0


def score_metrics(
    rankings_by_method: dict[str, dict[str, list[str]]],
    examples: list[dict[str, Any]],
    ks: list[int],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    ids = [example["id"] for example in examples]
    for method in METHODS:
        output[method] = {}
        for k in ks:
            recalls = [
                recall_at_k(
                    rankings_by_method[method][example["id"]],
                    set(example["gold_titles"]),
                    k,
                )
                for example in examples
            ]
            baseline = [
                recall_at_k(
                    rankings_by_method["bge_dense"][example["id"]],
                    set(example["gold_titles"]),
                    k,
                )
                for example in examples
            ]
            output[method][f"recall@{k}"] = sum(recalls) / len(recalls) if recalls else 0.0
            if method != "bge_dense":
                wins = sum(score > base for score, base in zip(recalls, baseline))
                losses = sum(score < base for score, base in zip(recalls, baseline))
                output[method][f"wl_t@{k}"] = {
                    "wins": wins,
                    "losses": losses,
                    "ties": len(ids) - wins - losses,
                }
    return output


def process_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss if Path("/proc").exists() else rss * 1024)


def resolve_device(requested: str, mock: bool) -> tuple[str, Any | None]:
    if mock:
        return "cpu", None
    try:
        import torch
    except ImportError as error:
        raise RuntimeError(
            "Model inference requires PyTorch; use --mock for CPU dry-runs."
        ) from error
    if requested == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = requested
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda was requested, but CUDA is unavailable.")
    return device, torch


def build_passage_pool(
    examples: list[dict[str, Any]], shared: bool
) -> tuple[list[dict[str, str]], int]:
    raw_count = sum(len(example["documents"]) for example in examples)
    passages: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for example in examples:
        for document in example["documents"]:
            passage = {
                "title": str(document["title"]),
                "text": passage_text(document),
            }
            key = (passage["title"], passage["text"])
            if shared and key in seen:
                continue
            seen.add(key)
            passages.append(passage)
    return passages, raw_count


def main() -> None:
    args = parse_args()
    dataset_path = args.dataset_path or default_dataset_path(args.dataset)
    annotations_path = args.annotations_path or default_annotations_path(args.dataset)
    examples = load_json(dataset_path)["examples"]
    if args.max_queries is not None:
        examples = examples[: args.max_queries]
    if not examples:
        raise ValueError(f"No examples found in {dataset_path}.")
    annotations = load_json(annotations_path)
    entity_lookup, query_entities_by_id = make_entity_lookup(examples, annotations)
    shared = args.pool_mode == "shared"
    raw_passage_count = sum(len(example["documents"]) for example in examples)
    corpus, _ = build_passage_pool(examples, shared=shared)
    coverage_count = sum(norm(passage["title"]) in entity_lookup for passage in corpus)
    corpus_stats = {
        "raw_passage_count": raw_passage_count,
        "unique_title_text_count": len(corpus) if shared else None,
        "entity_lookup_covered_passages": coverage_count,
        "entity_lookup_coverage": coverage_count / len(corpus) if corpus else 0.0,
        "entity_lookup_title_count": len(entity_lookup),
    }
    print(
        "Corpus: "
        f"raw={raw_passage_count}, unique_title_text={len(corpus)}, "
        f"entity_lookup_coverage={coverage_count}/{len(corpus)} "
        f"({corpus_stats['entity_lookup_coverage']:.1%})"
    )

    device, torch = resolve_device(args.device, args.mock)
    model_load_seconds: dict[str, float] = {}
    started = time.perf_counter()
    embedding: EmbeddingBackend
    if args.mock:
        embedding = MockEmbedding()
    else:
        embedding = HuggingFaceEmbeddingBackend(args.bge_model, device, args.batch_size)
    model_load_seconds["bge"] = time.perf_counter() - started

    started = time.perf_counter()
    cross_encoder: CrossEncoderBackend
    if args.mock:
        cross_encoder = MockCrossEncoder()
    else:
        cross_encoder = TransformersCrossEncoder(
            args.reranker_model, device, args.batch_size
        )
    model_load_seconds["cross_encoder"] = time.perf_counter() - started

    index_seconds = 0.0
    corpus_vectors: list[Any] = []
    if shared:
        started = time.perf_counter()
        corpus_vectors = embedding.embed_documents(
            [f"{passage['title']}\n{passage['text']}" for passage in corpus]
        )
        index_seconds = time.perf_counter() - started
    elif any(not example["documents"] for example in examples):
        raise ValueError("Per-question mode requires at least one candidate per example.")

    ks = [2, 5, 20, 50] if shared else [2, 5]
    timings = {
        stage: {"total_seconds": 0.0, "mean_ms_per_query": 0.0}
        for stage in ("bge_search", "two_hop_relik_rerank", "cross_encoder_rerank")
    }
    rankings_by_method: dict[str, dict[str, list[str]]] = {
        method: {} for method in METHODS
    }
    saved_results: list[dict[str, Any]] = []
    candidates_by_id: dict[str, list[dict[str, Any]]] = {}
    scores_by_id: dict[str, list[float]] = {}

    for example in examples:
        query_id = example["id"]
        question = example["question"]
        if shared:
            candidates = []
        else:
            candidates = [
                {
                    "title": str(doc["title"]),
                    "text": passage_text(doc),
                    "pool_rank": index,
                }
                for index, doc in enumerate(example["documents"])
            ]
            started = time.perf_counter()
            doc_vectors = embedding.embed_documents(
                [f"{candidate['title']}\n{candidate['text']}" for candidate in candidates]
            )
            query_vector = embedding.embed_query(question)
            bge_scores = cosine_scores(query_vector, doc_vectors)
            order = rank_indices(bge_scores)
            candidates = [
                {**candidates[index], "score": bge_scores[index], "pool_rank": rank}
                for rank, index in enumerate(order)
            ]
            bge_scores = [candidate["score"] for candidate in candidates]
            search_seconds = time.perf_counter() - started
        if shared:
            started = time.perf_counter()
            query_vector = embedding.embed_query(question)
            similarities = cosine_scores(query_vector, corpus_vectors)
            search_seconds = time.perf_counter() - started
            candidate_indices = rank_indices(similarities)[: args.top_k]
            candidates = [
                {**corpus[index], "score": similarities[index], "pool_rank": rank}
                for rank, index in enumerate(candidate_indices)
            ]
            bge_scores = [candidate["score"] for candidate in candidates]
        timings["bge_search"]["total_seconds"] += search_seconds
        candidates_by_id[query_id] = candidates
        scores_by_id[query_id] = bge_scores
        bge_order = list(range(len(candidates)))
        rankings_by_method["bge_dense"][query_id] = title_ranking(candidates, bge_order)

        ann_entities = query_entities_by_id.get(query_id, set())
        started = time.perf_counter()
        two_hop_order = combined_ranking(
            candidates,
            bge_scores,
            ann_entities,
            entity_lookup,
            seed_k=args.seed_k,
            beta=args.beta,
        )
        two_hop_scores = combined_scores(
            candidates,
            bge_scores,
            ann_entities,
            entity_lookup,
            seed_k=args.seed_k,
            beta=args.beta,
        )
        timings["two_hop_relik_rerank"]["total_seconds"] += time.perf_counter() - started
        rankings_by_method["two_hop_relik_combined"][query_id] = title_ranking(
            candidates, two_hop_order
        )

        started = time.perf_counter()
        cross_scores = cross_encoder.score(
            question,
            [f"{candidate['title']}\n{candidate['text']}" for candidate in candidates],
        )
        if len(cross_scores) != len(candidates):
            raise RuntimeError(
                f"Cross-encoder returned {len(cross_scores)} scores for "
                f"{len(candidates)} candidates ({query_id})."
            )
        cross_order = rank_indices(cross_scores)
        cross_normalized = minmax(cross_scores)
        cross_combined_scores = combined_scores(
            candidates,
            cross_normalized,
            ann_entities,
            entity_lookup,
            seed_k=args.seed_k,
            beta=args.beta,
        )
        cross_plus_order = combined_ranking(
            candidates,
            cross_normalized,
            ann_entities,
            entity_lookup,
            seed_k=args.seed_k,
            beta=args.beta,
        )
        timings["cross_encoder_rerank"]["total_seconds"] += time.perf_counter() - started
        rankings_by_method["cross_encoder"][query_id] = title_ranking(
            candidates, cross_order
        )
        rankings_by_method["cross_encoder_plus_two_hop"][query_id] = title_ranking(
            candidates, cross_plus_order
        )

        if args.save_rankings:
            method_orders = {
                "bge_dense": bge_order,
                "two_hop_relik_combined": two_hop_order,
                "cross_encoder": cross_order,
                "cross_encoder_plus_two_hop": cross_plus_order,
            }
            scores_by_method = {
                "bge_dense": bge_scores,
                "two_hop_relik_combined": two_hop_scores,
                "cross_encoder": cross_scores,
                "cross_encoder_plus_two_hop": cross_combined_scores,
            }
            saved_results.append(
                {
                    "id": query_id,
                    "question": question,
                    "semantic_ranking": title_ranking(candidates, bge_order),
                    "semantic_scores": {
                        candidate["title"]: bge_scores[index]
                        for index, candidate in enumerate(candidates)
                    },
                    "rankings": {
                        method: [
                            {
                                "rank": rank,
                                "title": candidates[index]["title"],
                                "text": candidates[index]["text"],
                                "score": scores_by_method[method][index],
                            }
                            for rank, index in enumerate(method_orders[method], 1)
                        ]
                        for method in METHODS
                    },
                }
            )

    query_count = len(examples)
    for stage in timings.values():
        stage["mean_ms_per_query"] = stage["total_seconds"] * 1000 / query_count
    splits: dict[str, list[dict[str, Any]]] = {"full": examples}
    if query_count > args.val_split_size:
        val_examples = examples[: args.val_split_size]
        heldout_examples = examples[args.val_split_size :]
        splits = {
            f"val_{len(val_examples)}": val_examples,
            f"heldout_{len(heldout_examples)}": heldout_examples,
            "full": examples,
        }
    metrics = {
        split_name: score_metrics(rankings_by_method, split_examples, ks)
        for split_name, split_examples in splits.items()
    }

    beta_sweep = None
    if args.beta_grid:
        validation_examples = examples[: args.val_split_size]
        beta_sweep = {}
        for beta in args.beta_grid:
            beta_rankings: dict[str, list[str]] = {}
            for example in validation_examples:
                query_id = example["id"]
                ordered = combined_ranking(
                    candidates_by_id[query_id],
                    scores_by_id[query_id],
                    query_entities_by_id.get(query_id, set()),
                    entity_lookup,
                    seed_k=args.seed_k,
                    beta=beta,
                )
                beta_rankings[query_id] = title_ranking(candidates_by_id[query_id], ordered)
            temp_rankings = dict(rankings_by_method)
            temp_rankings["two_hop_relik_combined"] = beta_rankings
            beta_sweep[str(beta)] = score_metrics(
                temp_rankings, validation_examples, ks
            )["two_hop_relik_combined"]

    device_info: dict[str, Any] = {"requested": args.device, "device": device}
    if device == "cuda" and torch is not None:
        device_info["gpu_name"] = torch.cuda.get_device_name()
        device_info["peak_cuda_allocated_mb"] = torch.cuda.max_memory_allocated() / (1024**2)
    else:
        device_info["gpu_name"] = None
        device_info["peak_cuda_allocated_mb"] = None
        device_info["process_peak_rss_mb"] = process_rss_bytes() / (1024**2)

    result: dict[str, Any] = {
        "configuration": {
            "dataset": args.dataset,
            "dataset_path": str(dataset_path),
            "annotations_path": str(annotations_path),
            "pool_mode": args.pool_mode,
            "top_k": args.top_k if shared else len(examples[0]["documents"]),
            "bge_model": args.bge_model,
            "reranker_model": args.reranker_model,
            "seed_k": args.seed_k,
            "beta": args.beta,
            "num_queries": query_count,
            "mock": args.mock,
        },
        "corpus": corpus_stats,
        "timing": {
            "model_load_seconds": model_load_seconds,
            "corpus_indexing_seconds": index_seconds if shared else None,
            "online_latency": timings,
        },
        "device": device_info,
        "metrics": metrics,
        "beta_sweep_val": beta_sweep,
    }
    if args.save_rankings:
        result["results"] = saved_results
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
    print(f"Saved evaluation: {args.output}")


if __name__ == "__main__":
    main()
