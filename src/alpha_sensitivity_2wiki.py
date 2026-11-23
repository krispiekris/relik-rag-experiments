import json
from pathlib import Path

import numpy as np


ANNOTATIONS_PATH = Path("data/2wiki_relik_annotations_1000.json")
EMBEDDINGS_PATH = Path("data/2wiki_embeddings_1000.json")
OUTPUT_PATH = Path("results/2wiki_alpha_sensitivity_1000.json")

ALPHAS = [
    0.0,
    0.01,
    0.025,
    0.05,
    0.075,
    0.10,
    0.125,
    0.15,
    0.20,
    0.25,
    0.50,
    1.00,
]

TOP_K_VALUES = [2, 5]


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def first_present(record, names, description):
    for name in names:
        if name in record:
            return record[name]

    raise KeyError(
        f"Could not find {description}. "
        f"Tried {names}. Available keys: {list(record)}"
    )


def entity_ids(entities):
    """Convert ReLiK entities into a set of comparable identifiers."""
    output = set()

    if entities is None:
        return output

    if isinstance(entities, dict):
        entities = list(entities.values())

    if not isinstance(entities, list):
        entities = [entities]

    for entity in entities:
        if isinstance(entity, str):
            output.add(entity.strip().lower())

        elif isinstance(entity, dict):
            value = (
                entity.get("id")
                or entity.get("uri")
                or entity.get("label")
                or entity.get("title")
                or entity.get("text")
                or entity.get("mention")
            )

            if value:
                output.add(str(value).strip().lower())

    return output


def cosine_scores(query_embedding, document_embeddings):
    query = np.asarray(query_embedding, dtype=np.float32)
    documents = np.asarray(document_embeddings, dtype=np.float32)

    query_norm = np.linalg.norm(query)
    document_norms = np.linalg.norm(documents, axis=1)

    denominator = document_norms * query_norm
    denominator[denominator == 0] = 1.0

    return (documents @ query) / denominator


def normalize_titles(titles):
    normalized = []

    for title in titles:
        if isinstance(title, str):
            normalized.append(title)
        elif isinstance(title, list) and title:
            normalized.append(str(title[0]))
        elif isinstance(title, dict):
            normalized.append(
                str(
                    title.get("title")
                    or title.get("name")
                    or title.get("document_title")
                )
            )
        else:
            normalized.append(str(title))

    return normalized


def recall_at_k(ranking, gold_titles, k):
    retrieved = set(ranking[:k])
    gold = set(gold_titles)

    if not gold:
        return 0.0

    return len(retrieved & gold) / len(gold)


annotations_by_id = load_json(ANNOTATIONS_PATH)
embeddings_file = load_json(EMBEDDINGS_PATH)
embeddings_by_id = embeddings_file["results"]

common_ids = [
    question_id
    for question_id in embeddings_by_id
    if question_id in annotations_by_id
]

print(f"Annotations: {len(annotations_by_id)}")
print(f"Embeddings:  {len(embeddings_by_id)}")
print(f"Matched:     {len(common_ids)}")

if not common_ids:
    raise RuntimeError("No matching question IDs were found.")

metrics = {
    alpha: {
        k: {
            "recall_sum": 0.0,
            "wins": 0,
            "losses": 0,
            "ties": 0,
        }
        for k in TOP_K_VALUES
    }
    for alpha in ALPHAS
}

processed = 0

for question_id in common_ids:
    embedding_record = embeddings_by_id[question_id]
    annotation_record = annotations_by_id[question_id]

    query_embedding = first_present(
        embedding_record,
        [
            "question_embedding",
            "query_embedding",
            "question_embeddings",
            "query_embeddings",
        ],
        "question embedding",
    )

    document_embeddings = first_present(
        embedding_record,
        [
            "document_embeddings",
            "doc_embeddings",
            "context_embeddings",
            "paragraph_embeddings",
        ],
        "document embeddings",
    )

    document_titles = first_present(
        embedding_record,
        [
            "document_titles",
            "doc_titles",
            "titles",
            "context_titles",
        ],
        "document titles",
    )

    gold_titles = first_present(
        embedding_record,
        [
            "gold_titles",
            "supporting_titles",
            "supporting_document_titles",
        ],
        "gold titles",
    )

    question_entities = first_present(
        annotation_record,
        [
            "question_entities",
            "query_entities",
            "entities",
        ],
        "question entities",
    )

    document_entities = first_present(
        annotation_record,
        [
            "document_entities",
            "doc_entities",
            "context_entities",
            "paragraph_entities",
        ],
        "document entities",
    )

    document_titles = normalize_titles(document_titles)
    gold_titles = normalize_titles(gold_titles)

    if isinstance(document_entities, dict):
        document_entities = [
            document_entities.get(title, [])
            for title in document_titles
        ]

    if not (
        len(document_titles)
        == len(document_embeddings)
        == len(document_entities)
    ):
        raise ValueError(
            f"{question_id}: inconsistent document counts: "
            f"titles={len(document_titles)}, "
            f"embeddings={len(document_embeddings)}, "
            f"entities={len(document_entities)}"
        )

    semantic_scores = cosine_scores(
        query_embedding,
        document_embeddings,
    )

    query_entity_set = entity_ids(question_entities)

    entity_scores = np.asarray(
        [
            len(query_entity_set & entity_ids(entities))
            for entities in document_entities
        ],
        dtype=np.float32,
    )

    baseline_order = np.argsort(-semantic_scores, kind="stable")
    baseline_ranking = [
        document_titles[index]
        for index in baseline_order
    ]

    baseline_recalls = {
        k: recall_at_k(baseline_ranking, gold_titles, k)
        for k in TOP_K_VALUES
    }

    for alpha in ALPHAS:
        hybrid_scores = semantic_scores + alpha * entity_scores
        hybrid_order = np.argsort(-hybrid_scores, kind="stable")

        hybrid_ranking = [
            document_titles[index]
            for index in hybrid_order
        ]

        for k in TOP_K_VALUES:
            hybrid_recall = recall_at_k(
                hybrid_ranking,
                gold_titles,
                k,
            )

            baseline_recall = baseline_recalls[k]
            entry = metrics[alpha][k]

            entry["recall_sum"] += hybrid_recall

            if hybrid_recall > baseline_recall:
                entry["wins"] += 1
            elif hybrid_recall < baseline_recall:
                entry["losses"] += 1
            else:
                entry["ties"] += 1

    processed += 1


results = []

print("\nAlpha sensitivity")
print("=" * 72)

for alpha in ALPHAS:
    alpha_result = {"alpha": alpha}

    print(f"\nAlpha = {alpha}")

    for k in TOP_K_VALUES:
        entry = metrics[alpha][k]
        recall = entry["recall_sum"] / processed

        alpha_result[f"recall@{k}"] = recall
        alpha_result[f"wins@{k}"] = entry["wins"]
        alpha_result[f"losses@{k}"] = entry["losses"]
        alpha_result[f"ties@{k}"] = entry["ties"]

        print(
            f"  Recall@{k}: {recall:.4f} | "
            f"W/L/T: {entry['wins']}/"
            f"{entry['losses']}/"
            f"{entry['ties']}"
        )

    results.append(alpha_result)


output = {
    "dataset": embeddings_file.get("dataset", "2WikiMultihopQA"),
    "embedding_model": embeddings_file.get("embedding_model"),
    "num_examples": processed,
    "alphas": ALPHAS,
    "results": results,
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT_PATH.open("w", encoding="utf-8") as f:
    json.dump(output, f, indent=2, ensure_ascii=False)

print(f"\nSaved results to: {OUTPUT_PATH}")