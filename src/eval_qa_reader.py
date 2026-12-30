"""Evaluate retrieval rankings with a frozen extractive QA reader."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import string
import tempfile
import time
from pathlib import Path
from typing import Any, Protocol
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
CACHE_METHODS = ("bge", "one_hop", "two_hop_combined")
SAVED_METHODS = (
    "bge_dense",
    "two_hop_relik_combined",
    "cross_encoder",
    "cross_encoder_plus_two_hop",
)
SPECIAL_ANSWERS = {"yes", "no", "noanswer"}
ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
ANSWER_PREFIX_RE = re.compile(r"^\s*answer\s*:\s*", re.IGNORECASE)


class Reader(Protocol):
    def generate(
        self,
        prompt: str,
        *,
        example: dict[str, Any],
        passages: list[dict[str, str]],
        gold_answers: list[str],
    ) -> str: ...


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(character for character in text if character not in string.punctuation)
    text = ARTICLES_RE.sub(" ", text)
    return " ".join(text.split())


def exact_match_score(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def f1_score(prediction: str, gold: str) -> float:
    prediction = normalize_answer(prediction)
    gold = normalize_answer(gold)
    if prediction in SPECIAL_ANSWERS or gold in SPECIAL_ANSWERS:
        return float(prediction == gold)
    prediction_tokens = prediction.split()
    gold_tokens = gold.split()
    common = set(prediction_tokens) & set(gold_tokens)
    overlap = sum(min(prediction_tokens.count(token), gold_tokens.count(token)) for token in common)
    if not overlap:
        return 0.0
    precision = overlap / len(prediction_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def answer_scores(prediction: str, gold_answers: list[str]) -> tuple[float, float]:
    return (
        max(exact_match_score(prediction, gold) for gold in gold_answers),
        max(f1_score(prediction, gold) for gold in gold_answers),
    )


def extract_answer(raw_output: str) -> str:
    quote_characters = "\"'“”‘’"
    answer = raw_output.strip().strip(quote_characters).strip()
    answer = ANSWER_PREFIX_RE.sub("", answer, count=1).strip()
    answer = answer.strip(quote_characters)
    return answer.rstrip("\r\n").strip()


def passage_text(document: dict[str, Any]) -> str:
    text = document.get("text")
    if isinstance(text, str):
        return text
    sentences = document.get("sentences")
    if isinstance(sentences, list):
        return " ".join(str(sentence) for sentence in sentences)
    return ""


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary_path = Path(file.name)
            json.dump(value, file, indent=2, ensure_ascii=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate cached retrieval rankings with a QA reader."
    )
    parser.add_argument("--dataset", choices=("hotpotqa", "2wiki"), default="hotpotqa")
    parser.add_argument("--dataset-path", type=Path)
    parser.add_argument("--retrieval-path", type=Path)
    parser.add_argument("--annotations-path", type=Path)
    parser.add_argument("--answers-path", type=Path)
    parser.add_argument("--rankings-path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument(
        "--split", choices=("all", "val_500", "heldout_500"), default="all"
    )
    parser.add_argument("--start-idx", type=int)
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--top-k-context", type=int, default=2)
    parser.add_argument("--seed-k", type=int, default=2)
    parser.add_argument("--beta", type=float, default=0.150)
    parser.add_argument(
        "--backend", choices=("mock", "ollama", "hf", "vllm"), default="mock"
    )
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--checkpoint-every", type=int, default=1)
    args = parser.parse_args()
    if args.top_k_context < 1:
        parser.error("--top-k-context must be positive")
    if args.seed_k < 1:
        parser.error("--seed-k must be positive")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if args.start_idx is not None and args.start_idx < 0:
        parser.error("--start-idx cannot be negative")
    if args.max_queries is not None and args.max_queries < 1:
        parser.error("--max-queries must be positive")
    if args.rankings_path and args.retrieval_path:
        parser.error("Use --rankings-path or --retrieval-path, not both.")
    return args


def default_paths(args: argparse.Namespace) -> None:
    if args.dataset_path is None:
        dataset_file = (
            "hotpotqa_validation_1000.json"
            if args.dataset == "hotpotqa"
            else "2wiki_dev_1000.json"
        )
        args.dataset_path = ROOT / "data" / dataset_file
    if args.annotations_path is None and args.rankings_path is None:
        annotation_file = (
            "relik_annotations_1000.json"
            if args.dataset == "hotpotqa"
            else "2wiki_relik_annotations_1000.json"
        )
        args.annotations_path = ROOT / "data" / annotation_file
    if args.retrieval_path is None and args.rankings_path is None:
        if args.dataset == "hotpotqa":
            args.retrieval_path = ROOT / "results/retrieval_1000.json"
        else:
            args.retrieval_path = ROOT / "data/2wiki_embeddings_1000.json"
    if args.output is None:
        args.output = ROOT / f"results/{args.dataset}_qa_reader.json"


def _validate_answers(value: Any, query_id: str) -> list[str]:
    if isinstance(value, str):
        answers = [value]
    elif isinstance(value, list) and value and all(isinstance(item, str) for item in value):
        answers = value
    else:
        raise ValueError(
            f"Gold answer for {query_id} must be a non-empty string or list of strings."
        )
    if not any(answer.strip() for answer in answers):
        raise ValueError(f"Gold answer for {query_id} is empty.")
    return answers


def load_answers(
    examples: list[dict[str, Any]],
    answers_path: Path | None,
    *,
    allow_synthetic_mock: bool,
) -> tuple[dict[str, list[str]], str]:
    if answers_path is not None:
        sidecar = load_json(answers_path)
        if isinstance(sidecar, list):
            answers_by_id: dict[str, Any] = {}
            for entry in sidecar:
                if not isinstance(entry, dict) or "id" not in entry or "answer" not in entry:
                    raise ValueError(
                        "Answer sidecar lists must contain objects with 'id' and 'answer'."
                    )
                query_id = str(entry["id"])
                if query_id in answers_by_id:
                    raise ValueError(f"Duplicate answer ID in sidecar: {query_id}")
                answers_by_id[query_id] = entry["answer"]
        elif isinstance(sidecar, dict):
            answers_by_id = sidecar
        else:
            raise ValueError(
                "Answer sidecar must be an {id: answer} object or a list of {id, answer} objects."
            )
        source = f"sidecar:{answers_path}"
    else:
        answers_by_id = {}
        for example in examples:
            if "answer" in example:
                answers_by_id[example["id"]] = example["answer"]
            elif "answers" in example:
                answers_by_id[example["id"]] = example["answers"]
        source = "dataset_embedded"

    missing = [example["id"] for example in examples if example["id"] not in answers_by_id]
    if missing:
        if answers_path is None and not answers_by_id and allow_synthetic_mock:
            return (
                {example["id"]: [f"mock-answer-{example['id']}"] for example in examples},
                "synthetic_mock",
            )
        message = (
            f"Missing gold answers for {len(missing)} selected query/queries "
            f"(first missing ID: {missing[0]}). Pass --answers-path or run "
            "src/export_gold_answers.py to create an answer sidecar."
        )
        raise ValueError(message)

    answers = {
        example["id"]: _validate_answers(answers_by_id[example["id"]], example["id"])
        for example in examples
    }
    return answers, source


def select_examples(
    examples: list[dict[str, Any]], args: argparse.Namespace
) -> list[dict[str, Any]]:
    indexed = [{**example, "_dataset_index": index} for index, example in enumerate(examples)]
    if args.split == "val_500":
        indexed = [example for example in indexed if example["_dataset_index"] < 500]
    elif args.split == "heldout_500":
        indexed = [example for example in indexed if example["_dataset_index"] >= 500]
    if args.start_idx is not None:
        indexed = [
            example
            for example in indexed
            if example["_dataset_index"] >= args.start_idx
        ]
    if args.max_queries is not None:
        indexed = indexed[: args.max_queries]
    if not indexed:
        raise ValueError("The requested split/index range selected no queries.")
    return indexed


def index_records(value: Any, *, description: str) -> dict[str, dict[str, Any]]:
    if isinstance(value, dict):
        if isinstance(value.get("results"), list):
            records = value["results"]
        elif isinstance(value.get("results"), dict):
            return {str(key): record for key, record in value["results"].items()}
        else:
            return {str(key): record for key, record in value.items()}
    elif isinstance(value, list):
        records = value
    else:
        raise ValueError(f"{description} must contain a JSON object or list.")
    output: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict) or "id" not in record:
            raise ValueError(f"Every {description} record must contain an id.")
        query_id = str(record["id"])
        if query_id in output:
            raise ValueError(f"Duplicate {description} ID: {query_id}")
        output[query_id] = record
    return output


def _normalized(value: str) -> str:
    return " ".join(value.casefold().split())


def _ranked_titles_with_score(
    titles: list[str], scores: dict[str, Any], signals: dict[str, int], weight: float
) -> list[str]:
    ranked = []
    for index, title in enumerate(titles):
        if title not in scores:
            raise KeyError(f"Missing semantic score for candidate title {title!r}")
        ranked.append((title, float(scores[title]) + weight * signals.get(title, 0), index))
    ranked.sort(key=lambda row: (-row[1], row[2]))
    return [row[0] for row in ranked]


def cache_rankings(
    example: dict[str, Any],
    retrieval: dict[str, Any],
    annotation: dict[str, Any],
    *,
    seed_k: int,
    beta: float,
) -> dict[str, list[str]]:
    semantic_ranking = retrieval.get("semantic_ranking")
    semantic_scores = retrieval.get("semantic_scores")
    if not isinstance(semantic_ranking, list) or not isinstance(semantic_scores, dict):
        raise ValueError(f"Retrieval record {example['id']} lacks semantic rankings/scores.")
    semantic_ranking = [str(title) for title in semantic_ranking]
    query_entities = {
        _normalized(str(entity)) for entity in annotation.get("query_entities", [])
    }
    document_entities = annotation.get("document_entities", {})
    one_hop = retrieval.get("hybrid_ranking")
    if not isinstance(one_hop, list):
        one_hop_signals = {
            title: int(_normalized(title) in query_entities)
            for title in semantic_ranking
        }
        one_hop = _ranked_titles_with_score(
            semantic_ranking, semantic_scores, one_hop_signals, 0.10
        )

    seed_titles = semantic_ranking[:seed_k]
    seed_set = set(seed_titles)
    bridge_entities = {
        _normalized(str(entity))
        for title in seed_titles
        for entity in document_entities.get(title, [])
    }
    two_hop_signals = {
        title: int(
            _normalized(title) in query_entities
            or (title not in seed_set and _normalized(title) in bridge_entities)
        )
        for title in semantic_ranking
    }
    two_hop = _ranked_titles_with_score(
        semantic_ranking, semantic_scores, two_hop_signals, beta
    )
    return {
        "bge": semantic_ranking,
        "one_hop": [str(title) for title in one_hop],
        "two_hop_combined": two_hop,
    }


def saved_rankings(record: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    rankings = record.get("rankings")
    if not isinstance(rankings, dict):
        raise ValueError(f"Saved rankings record {record.get('id')} has no rankings object.")
    output: dict[str, list[dict[str, str]]] = {}
    for method, entries in rankings.items():
        if not isinstance(entries, list):
            raise ValueError(f"Saved ranking {method!r} must be a list.")
        if entries and isinstance(entries[0], dict):
            ordered = sorted(entries, key=lambda row: int(row.get("rank", 0)))
            output[method] = [
                {"title": str(row["title"]), "text": str(row.get("text", ""))}
                for row in ordered
            ]
        else:
            output[method] = [
                {"title": str(title), "text": ""} for title in entries
            ]
    return output


def _document_lookup(example: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(document["title"]): document
        for document in example.get("documents", [])
        if isinstance(document, dict) and "title" in document
    }


def context_for_titles(
    example: dict[str, Any],
    titles: list[str],
    top_k: int,
    saved_passages: dict[str, dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    document_lookup = _document_lookup(example)
    contexts = []
    seen: set[str] = set()
    for title in titles:
        if title in seen:
            continue
        seen.add(title)
        saved = (saved_passages or {}).get(title)
        document = document_lookup.get(title)
        if saved is not None:
            text = saved["text"] or (passage_text(document) if document else "")
        elif document is not None:
            text = passage_text(document)
        else:
            continue
        contexts.append({"title": title, "text": text})
        if len(contexts) >= top_k:
            break
    return contexts


def gold_context(
    example: dict[str, Any], top_k: int
) -> list[dict[str, str]]:
    gold_titles = set(example.get("gold_titles", []))
    return context_for_titles(
        example, sorted(gold_titles), top_k
    )


def build_prompt(question: str, passages: list[dict[str, str]]) -> str:
    context = "\n\n".join(
        f"[{passage['title']}]\n{passage['text']}" for passage in passages
    )
    return (
        "Answer the question using the passages. Output ONLY the short final "
        "answer (or yes/no), with no explanation.\n\n"
        f"Question: {question}\n\n"
        f"Passages:\n{context}\n\nAnswer:"
    )


class MockReader:
    def generate(
        self,
        prompt: str,
        *,
        example: dict[str, Any],
        passages: list[dict[str, str]],
        gold_answers: list[str],
    ) -> str:
        del prompt
        gold_titles = set(example.get("gold_titles", []))
        context_titles = {passage["title"] for passage in passages}
        if gold_titles and gold_titles.issubset(context_titles):
            return f"Answer: {gold_answers[0]}"
        return "mock-distractor"


class OllamaReader:
    def __init__(self, model: str, base_url: str) -> None:
        self.model = model
        self.url = base_url.rstrip("/")
        if not self.url.endswith("/api/generate"):
            self.url += "/api/generate"

    def generate(
        self,
        prompt: str,
        *,
        example: dict[str, Any],
        passages: list[dict[str, str]],
        gold_answers: list[str],
    ) -> str:
        del example, passages, gold_answers
        payload = json.dumps(
            {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": 0},
            }
        ).encode("utf-8")
        request = Request(
            self.url, data=payload, headers={"Content-Type": "application/json"}
        )
        with urlopen(request, timeout=300) as response:
            result = json.loads(response.read().decode("utf-8"))
        if not isinstance(result.get("response"), str):
            raise ValueError("Ollama response did not contain a string 'response'.")
        return result["response"]


class HuggingFaceReader:
    def __init__(self, model_name: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()

    def generate(
        self,
        prompt: str,
        *,
        example: dict[str, Any],
        passages: list[dict[str, str]],
        gold_answers: list[str],
    ) -> str:
        del example, passages, gold_answers
        inputs = self.tokenizer(prompt, return_tensors="pt")
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        with self.torch.inference_mode():
            generated = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=32
            )
        prompt_length = inputs["input_ids"].shape[1]
        return self.tokenizer.decode(
            generated[0][prompt_length:], skip_special_tokens=True
        )


class VLLMReader:
    def __init__(self, model_name: str) -> None:
        try:
            from vllm import LLM, SamplingParams
        except ImportError as error:
            raise RuntimeError(
                "The vLLM backend requires vllm to be installed in this environment."
            ) from error
        self.model = LLM(model=model_name)
        self.sampling_params = SamplingParams(temperature=0.0, max_tokens=32)

    def generate(
        self,
        prompt: str,
        *,
        example: dict[str, Any],
        passages: list[dict[str, str]],
        gold_answers: list[str],
    ) -> str:
        del example, passages, gold_answers
        output = self.model.generate([prompt], self.sampling_params)
        return output[0].outputs[0].text


def build_reader(args: argparse.Namespace) -> Reader:
    if args.backend == "mock":
        return MockReader()
    if args.backend == "ollama":
        return OllamaReader(args.model, args.ollama_url)
    if args.backend == "hf":
        return HuggingFaceReader(args.model)
    if args.backend == "vllm":
        return VLLMReader(args.model)
    raise ValueError(f"Unknown reader backend: {args.backend}")


def _sign_test_p_value(wins: int, losses: int) -> float:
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
    return min(
        1.0,
        2.0 * math.exp(
            peak + math.log(sum(math.exp(term - peak) for term in log_terms))
        ),
    )


def _bootstrap_ci(deltas: list[float], *, n_boot: int = 10_000, seed: int = 42) -> list[float]:
    if not deltas:
        raise ValueError("Cannot bootstrap an empty paired sample.")
    rng = random.Random(seed)
    count = len(deltas)
    samples = sorted(
        sum(deltas[rng.randrange(count)] for _ in range(count)) / count
        for _ in range(n_boot)
    )

    def quantile(probability: float) -> float:
        position = (len(samples) - 1) * probability
        lower = math.floor(position)
        upper = math.ceil(position)
        return samples[lower] + (samples[upper] - samples[lower]) * (position - lower)

    return [quantile(0.025), quantile(0.975)]


def _split_groups(
    selected: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    groups = {"full": selected}
    validation = [row for row in selected if row["_dataset_index"] < 500]
    heldout = [row for row in selected if row["_dataset_index"] >= 500]
    if validation:
        groups["val_500"] = validation
    if heldout:
        groups["heldout_500"] = heldout
    return groups


def summarize(
    groups: dict[str, list[dict[str, Any]]],
    methods: list[str],
    predictions: dict[str, dict[str, dict[str, Any]]],
    *,
    compare_pair: tuple[str, str] | None,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for split_name, examples in groups.items():
        ids = [example["id"] for example in examples]
        method_metrics: dict[str, Any] = {}
        for method in methods:
            rows = [predictions[method][qid] for qid in ids if qid in predictions[method]]
            if rows:
                method_metrics[method] = {
                    "num_queries": len(rows),
                    "em": sum(row["em"] for row in rows) / len(rows),
                    "f1": sum(row["f1"] for row in rows) / len(rows),
                }
            else:
                method_metrics[method] = {"num_queries": 0, "em": None, "f1": None}

        comparisons = {}
        if compare_pair is not None:
            improved, baseline = compare_pair
            common_ids = [
                qid
                for qid in ids
                if qid in predictions[improved] and qid in predictions[baseline]
            ]
            if common_ids:
                comparison_metrics = {}
                for metric in ("em", "f1"):
                    deltas = [
                        predictions[improved][qid][metric]
                        - predictions[baseline][qid][metric]
                        for qid in common_ids
                    ]
                    wins = sum(delta > 0 for delta in deltas)
                    losses = sum(delta < 0 for delta in deltas)
                    comparison_metrics[metric] = {
                        "mean_delta": sum(deltas) / len(deltas),
                        "wins": wins,
                        "losses": losses,
                        "ties": len(deltas) - wins - losses,
                        "bootstrap_95_ci": _bootstrap_ci(deltas),
                        "sign_test_p_value": _sign_test_p_value(wins, losses),
                    }
                comparisons[f"{improved}_vs_{baseline}"] = comparison_metrics
        output[split_name] = {
            "num_queries": len(ids),
            "methods": method_metrics,
            "paired_comparisons": comparisons,
        }
    return output


def _existing_predictions(
    output_path: Path, configuration: dict[str, Any], methods: list[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    if not output_path.exists():
        return {method: {} for method in methods}
    existing = load_json(output_path)
    if existing.get("configuration") != configuration:
        raise ValueError(
            f"Existing output {output_path} has a different configuration; "
            "choose another --output path to start a fresh run."
        )
    stored = existing.get("predictions")
    if not isinstance(stored, dict):
        raise ValueError(f"Existing output {output_path} has no predictions object.")
    predictions: dict[str, dict[str, dict[str, Any]]] = {}
    for method in methods:
        method_rows = stored.get(method, {})
        if not isinstance(method_rows, dict):
            raise ValueError(f"Existing predictions for {method} are invalid.")
        predictions[method] = {str(qid): row for qid, row in method_rows.items()}
    return predictions


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    default_paths(args)
    dataset = load_json(args.dataset_path)
    all_examples = dataset.get("examples")
    if not isinstance(all_examples, list):
        raise ValueError(f"Dataset must contain an examples list: {args.dataset_path}")
    examples = select_examples(all_examples, args)

    gold_answers, gold_source = load_answers(
        examples,
        args.answers_path,
        allow_synthetic_mock=args.backend == "mock",
    )

    examples_by_id = {example["id"]: example for example in examples}
    if len(examples_by_id) != len(examples):
        raise ValueError("Dataset contains duplicate query IDs.")
    if args.rankings_path is None:
        annotations = load_json(args.annotations_path)
    else:
        annotations = {}
    if not isinstance(annotations, dict):
        raise ValueError(f"Annotations must be a JSON object: {args.annotations_path}")

    retrieval_by_id: dict[str, dict[str, Any]] = {}
    saved_by_id: dict[str, dict[str, Any]] = {}
    if args.rankings_path is not None:
        saved_by_id = index_records(
            load_json(args.rankings_path), description="saved rankings"
        )
        if not saved_by_id:
            raise ValueError(f"No query rankings found in {args.rankings_path}.")
        available_methods = list(saved_rankings(next(iter(saved_by_id.values()))))
        if not available_methods:
            raise ValueError(f"No methods found in saved rankings: {args.rankings_path}")
    else:
        retrieval_by_id = index_records(
            load_json(args.retrieval_path), description="retrieval results"
        )
        available_methods = [*CACHE_METHODS, "gold_oracle"]

    methods = args.methods or available_methods
    missing_methods = sorted(set(methods) - set(available_methods) - {"gold_oracle"})
    if missing_methods:
        raise ValueError(
            f"Requested methods not available in input: {', '.join(missing_methods)}"
        )
    if len(set(methods)) != len(methods):
        raise ValueError("--methods contains duplicate method names.")
    if "gold_oracle" not in methods and (args.methods is None or "gold_oracle" in args.methods):
        methods = [*methods, "gold_oracle"]

    for example in examples:
        query_id = example["id"]
        if args.rankings_path is not None:
            if query_id not in saved_by_id:
                raise KeyError(f"Saved rankings are missing query {query_id}.")
            row = saved_by_id[query_id]
            method_rankings = saved_rankings(row)
            for method in methods:
                if method != "gold_oracle" and method not in method_rankings:
                    raise KeyError(f"Saved rankings for {query_id} lack method {method}.")
        else:
            if query_id not in retrieval_by_id:
                raise KeyError(f"Retrieval results are missing query {query_id}.")
            if query_id not in annotations:
                raise KeyError(f"Annotations are missing query {query_id}.")
            cache_rankings(
                example,
                retrieval_by_id[query_id],
                annotations[query_id],
                seed_k=args.seed_k,
                beta=args.beta,
            )

    configuration = {
        "dataset": args.dataset,
        "dataset_path": str(args.dataset_path),
        "retrieval_path": str(args.retrieval_path) if args.retrieval_path else None,
        "rankings_path": str(args.rankings_path) if args.rankings_path else None,
        "annotations_path": str(args.annotations_path) if args.annotations_path else None,
        "gold_source": gold_source,
        "backend": args.backend,
        "model": args.model,
        "top_k_context": args.top_k_context,
        "seed_k": args.seed_k,
        "beta": args.beta,
        "methods": methods,
        "split": args.split,
        "start_idx": args.start_idx,
        "max_queries": args.max_queries,
        "query_ids": [example["id"] for example in examples],
    }
    predictions = _existing_predictions(args.output, configuration, methods)
    selected_ids = set(configuration["query_ids"])
    for method in methods:
        extra_ids = set(predictions[method]) - selected_ids
        if extra_ids:
            raise ValueError(
                f"Existing output contains predictions outside this query selection: "
                f"{next(iter(extra_ids))}"
            )

    reader = build_reader(args)
    groups = _split_groups(examples)
    paired_methods = (
        ("two_hop_combined", "bge")
        if {"two_hop_combined", "bge"}.issubset(methods)
        else (
            ("two_hop_relik_combined", "bge_dense")
            if {"two_hop_relik_combined", "bge_dense"}.issubset(methods)
            else None
        )
    )

    completed_since_checkpoint = 0
    for example in examples:
        query_id = example["id"]
        if all(query_id in predictions[method] for method in methods):
            continue
        if args.rankings_path is not None:
            row = saved_by_id[query_id]
            method_passages = saved_rankings(row)
        else:
            row = retrieval_by_id[query_id]
            rankings = cache_rankings(
                example,
                row,
                annotations[query_id],
                seed_k=args.seed_k,
                beta=args.beta,
            )
            method_passages = {}
            for method, titles in rankings.items():
                method_passages[method] = context_for_titles(
                    example, titles, args.top_k_context
                )
        method_passages["gold_oracle"] = gold_context(example, args.top_k_context)

        query_results: dict[str, dict[str, Any]] = {}
        for method in methods:
            if query_id in predictions[method]:
                query_results[method] = predictions[method][query_id]
                continue
            if args.rankings_path is not None and method != "gold_oracle":
                passages = method_passages[method][: args.top_k_context]
            else:
                passages = method_passages[method]
            prompt = build_prompt(example["question"], passages)
            started = time.perf_counter()
            raw_output = reader.generate(
                prompt,
                example=example,
                passages=passages,
                gold_answers=gold_answers[query_id],
            )
            elapsed = time.perf_counter() - started
            extracted = extract_answer(raw_output)
            em, f1 = answer_scores(extracted, gold_answers[query_id])
            query_results[method] = {
                "id": query_id,
                "question": example["question"],
                "gold_answers": gold_answers[query_id],
                "context_titles": [passage["title"] for passage in passages],
                "raw_output": raw_output,
                "extracted_answer": extracted,
                "em": em,
                "f1": f1,
                "elapsed_seconds": elapsed,
            }

        for method, result in query_results.items():
            predictions[method][query_id] = result
        completed_since_checkpoint += 1
        if completed_since_checkpoint % args.checkpoint_every == 0:
            write_output(args.output, configuration, predictions, methods, groups, paired_methods)

    output = write_output(
        args.output, configuration, predictions, methods, groups, paired_methods
    )
    return output


def write_output(
    path: Path,
    configuration: dict[str, Any],
    predictions: dict[str, dict[str, dict[str, Any]]],
    methods: list[str],
    groups: dict[str, list[dict[str, Any]]],
    compare_pair: tuple[str, str] | None,
) -> dict[str, Any]:
    summaries = summarize(groups, methods, predictions, compare_pair=compare_pair)
    timings = {}
    for method in methods:
        rows = list(predictions[method].values())
        seconds = sum(row["elapsed_seconds"] for row in rows)
        timings[method] = {
            "wall_clock_seconds": seconds,
            "mean_ms_per_query": seconds * 1000 / len(rows) if rows else 0.0,
            "num_queries": len(rows),
        }
    output = {
        "configuration": configuration,
        "summary": summaries,
        "timing": timings,
        "predictions": {
            method: {
                example_id: predictions[method][example_id]
                for example_id in configuration["query_ids"]
                if example_id in predictions[method]
            }
            for method in methods
        },
    }
    write_json_atomic(path, output)
    return output


def main() -> None:
    args = parse_args()
    output = run_evaluation(args)
    for split, report in output["summary"].items():
        print(f"{split}: {report['num_queries']} queries")
        for method, metrics in report["methods"].items():
            print(
                f"  {method}: EM={metrics['em']!s} F1={metrics['f1']!s} "
                f"(n={metrics['num_queries']})"
            )
    print(f"Saved QA evaluation: {args.output}")


if __name__ == "__main__":
    main()
