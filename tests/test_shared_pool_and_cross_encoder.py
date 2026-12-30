import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import eval_shared_pool_and_cross_encoder as evaluator


def fixture_data():
    examples = [
        {
            "id": "q1",
            "question": "Which city is associated with Alice?",
            "gold_titles": ["Alice"],
            "documents": [
                {"title": "Seed", "text": "Alice is a scientist from Paris."},
                {"title": "Alice", "text": "Alice lives in Paris."},
            ],
        },
        {
            "id": "q2",
            "question": "Where did Bob live?",
            "gold_titles": ["Bob"],
            "documents": [
                {"title": "Seed", "text": "Alice is a scientist from Paris."},
                {"title": "Bob", "text": "Bob was born in Rome."},
            ],
        },
        {
            "id": "q3",
            "question": "Which person is in Berlin?",
            "gold_titles": ["Carol"],
            "documents": [
                {"title": "Seed", "text": "Carol lives in Berlin."},
                {"title": "Carol", "text": "Carol works in Berlin."},
            ],
        },
    ]
    annotations = {
        "q1": {
            "question": examples[0]["question"],
            "query_entities": ["Alice"],
            "document_entities": {"Seed": ["Alice"], "Alice": ["Paris"]},
        },
        "q2": {
            "question": examples[1]["question"],
            "query_entities": ["Bob"],
            "document_entities": {"Seed": ["Bob"], "Bob": ["Rome"]},
        },
        "q3": {
            "question": examples[2]["question"],
            "query_entities": ["Carol"],
            "document_entities": {"Seed": ["Carol"], "Carol": ["Berlin"]},
        },
    }
    return examples, annotations


class SharedPoolCrossEncoderTests(unittest.TestCase):
    def run_evaluation(self, mode="shared", extra_args=None):
        examples, annotations = fixture_data()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_path = root / "dataset.json"
            annotations_path = root / "annotations.json"
            output_path = root / "evaluation.json"
            dataset_path.write_text(json.dumps({"examples": examples}), encoding="utf-8")
            annotations_path.write_text(json.dumps(annotations), encoding="utf-8")
            argv = [
                "eval_shared_pool_and_cross_encoder.py",
                "--dataset",
                "2wiki",
                "--dataset-path",
                str(dataset_path),
                "--annotations-path",
                str(annotations_path),
                "--output",
                str(output_path),
                "--pool-mode",
                mode,
                "--top-k",
                "4",
                "--device",
                "cpu",
                "--mock",
                *(extra_args or []),
            ]
            with (
                patch("sys.argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                evaluator.main()
            return json.loads(output_path.read_text(encoding="utf-8"))

    def test_shared_pool_deduplicates_and_saves_rankings_and_telemetry(self):
        result = self.run_evaluation(
            extra_args=["--save-rankings", "--beta-grid", "0", "0.15"]
        )
        self.assertEqual(result["corpus"]["raw_passage_count"], 6)
        self.assertEqual(result["corpus"]["unique_title_text_count"], 5)
        self.assertEqual(result["corpus"]["entity_lookup_coverage"], 1.0)
        self.assertIn("bge_search", result["timing"]["online_latency"])
        self.assertIn("cross_encoder", result["timing"]["model_load_seconds"])
        self.assertEqual(set(result["metrics"]["full"]), set(evaluator.METHODS))
        self.assertEqual(len(result["results"]), 3)
        self.assertIn("semantic_ranking", result["results"][0])
        self.assertEqual(
            set(result["results"][0]["rankings"]), set(evaluator.METHODS)
        )
        self.assertIn("0.15", result["beta_sweep_val"])

    def test_per_question_mode_uses_direct_candidate_pool_and_recall_ks(self):
        result = self.run_evaluation(
            "per_question", ["--save-rankings", "--val-split-size", "2"]
        )
        self.assertEqual(result["configuration"]["top_k"], 2)
        self.assertIsNone(result["timing"]["corpus_indexing_seconds"])
        self.assertEqual(set(result["metrics"]), {"val_2", "heldout_1", "full"})
        self.assertEqual(
            set(result["metrics"]["full"]["bge_dense"]),
            {"recall@2", "recall@5"},
        )
        self.assertIn("wl_t@2", result["metrics"]["val_2"]["cross_encoder"])
        self.assertEqual(len(result["results"][0]["rankings"]["bge_dense"]), 2)

    def test_combined_reranking_uses_stable_ties_and_two_hop_entity_lookup(self):
        candidates = [
            {"title": "Seed"},
            {"title": "Bridge"},
            {"title": "Other"},
        ]
        order = evaluator.combined_ranking(
            candidates,
            [0.8, 0.65, 0.7],
            set(),
            {"seed": {"bridge"}},
            seed_k=1,
            beta=0.15,
        )
        self.assertEqual(order, [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
