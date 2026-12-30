import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import eval_qa_reader, eval_shared_pool_and_cross_encoder


ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _run_reader(args):
    with (
        patch("sys.argv", ["eval_qa_reader.py", *args]),
        contextlib.redirect_stdout(io.StringIO()),
    ):
        eval_qa_reader.main()


def _tiny_inputs(directory: Path):
    examples = [
        {
            "id": f"q{index}",
            "question": f"Where is person {index}?",
            "gold_titles": [f"Gold {index}"],
            "documents": [
                {"title": f"Gold {index}", "text": f"Person {index} lives in Paris."},
                {"title": f"Other {index}", "text": "A distracting passage."},
            ],
        }
        for index in range(3)
    ]
    retrieval = {
        "results": [
            {
                "id": example["id"],
                "semantic_ranking": [f"Other {index}", f"Gold {index}"],
                "semantic_scores": {f"Other {index}": 0.9, f"Gold {index}": 0.8},
                "hybrid_ranking": [f"Gold {index}", f"Other {index}"],
            }
            for index, example in enumerate(examples)
        ]
    }
    annotations = {
        example["id"]: {
            "query_entities": [],
            "document_entities": {},
        }
        for example in examples
    }
    dataset_path = directory / "dataset.json"
    retrieval_path = directory / "retrieval.json"
    annotations_path = directory / "annotations.json"
    answers_path = directory / "answers.json"
    _write_json(dataset_path, {"examples": examples})
    _write_json(retrieval_path, retrieval)
    _write_json(annotations_path, annotations)
    _write_json(answers_path, {example["id"]: f"answer-{index}" for index, example in enumerate(examples)})
    return dataset_path, retrieval_path, annotations_path, answers_path


class QAReaderScoringTests(unittest.TestCase):
    def test_official_normalization_and_em_f1_edge_cases(self):
        self.assertEqual(eval_qa_reader.normalize_answer("The,  A CAT!"), "cat")
        self.assertEqual(
            eval_qa_reader.normalize_answer("  AN\tanswer;  here "),
            "answer here",
        )
        self.assertEqual(eval_qa_reader.exact_match_score("The U.S.!", "us"), 1.0)
        self.assertEqual(eval_qa_reader.f1_score("yes", "no"), 0.0)
        self.assertEqual(eval_qa_reader.f1_score("noanswer", "yes"), 0.0)
        self.assertAlmostEqual(eval_qa_reader.f1_score("red blue", "red green"), 0.5)
        self.assertEqual(
            eval_qa_reader.answer_scores("William Shakespeare", ["Shakespeare", "William Shakespeare"]),
            (1.0, 1.0),
        )

    def test_answer_sidecar_shapes_and_embedded_aliases(self):
        examples = [{"id": "q1", "answer": "embedded"}]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            object_path = root / "object.json"
            list_path = root / "list.json"
            _write_json(object_path, {"q1": ["first", "second"]})
            _write_json(list_path, [{"id": "q1", "answer": "answer"}])
            self.assertEqual(
                eval_qa_reader.load_answers(examples, object_path, allow_synthetic_mock=False)[0],
                {"q1": ["first", "second"]},
            )
            self.assertEqual(
                eval_qa_reader.load_answers(examples, list_path, allow_synthetic_mock=False)[0],
                {"q1": ["answer"]},
            )
            self.assertEqual(
                eval_qa_reader.load_answers(examples, None, allow_synthetic_mock=False)[0],
                {"q1": ["embedded"]},
            )

    def test_cache_mode_mock_end_to_end_on_real_five_query_slice(self):
        examples = json.loads(
            (ROOT / "data/hotpotqa_validation_1000.json").read_text(encoding="utf-8")
        )["examples"][:5]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            answers_path = root / "answers.json"
            _write_json(
                answers_path,
                {example["id"]: f"answer-{index}" for index, example in enumerate(examples)},
            )
            output_path = root / "cache_eval.json"
            _run_reader(
                [
                    "--dataset",
                    "hotpotqa",
                    "--dataset-path",
                    str(ROOT / "data/hotpotqa_validation_1000.json"),
                    "--retrieval-path",
                    str(ROOT / "results/retrieval_1000.json"),
                    "--annotations-path",
                    str(ROOT / "data/relik_annotations_1000.json"),
                    "--answers-path",
                    str(answers_path),
                    "--max-queries",
                    "5",
                    "--top-k-context",
                    "2",
                    "--backend",
                    "mock",
                    "--output",
                    str(output_path),
                ]
            )
            result = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(result["configuration"]["gold_source"], f"sidecar:{answers_path}")
            self.assertEqual(len(result["predictions"]["gold_oracle"]), 5)
            self.assertEqual(
                result["summary"]["full"]["methods"]["gold_oracle"]["em"], 1.0
            )
            for method_predictions in result["predictions"].values():
                self.assertEqual(len(method_predictions), 5)
                self.assertTrue(
                    all("raw_output" in row and "extracted_answer" in row for row in method_predictions.values())
                )
            self.assertIn("mean_ms_per_query", result["timing"]["bge"])

    def test_saved_rankings_from_shared_pool_evaluator_are_accepted(self):
        dataset_path = ROOT / "data/hotpotqa_validation_1000.json"
        annotations_path = ROOT / "data/relik_annotations_1000.json"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            rankings_path = root / "rankings.json"
            with (
                patch(
                    "sys.argv",
                    [
                        "eval_shared_pool_and_cross_encoder.py",
                        "--dataset",
                        "hotpotqa",
                        "--dataset-path",
                        str(dataset_path),
                        "--annotations-path",
                        str(annotations_path),
                        "--output",
                        str(rankings_path),
                        "--pool-mode",
                        "per_question",
                        "--max-queries",
                        "5",
                        "--device",
                        "cpu",
                        "--mock",
                        "--save-rankings",
                    ],
                ),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                eval_shared_pool_and_cross_encoder.main()
            saved = json.loads(rankings_path.read_text(encoding="utf-8"))
            self.assertEqual(
                set(saved["results"][0]["rankings"]),
                set(eval_shared_pool_and_cross_encoder.METHODS),
            )

            examples = json.loads(dataset_path.read_text(encoding="utf-8"))["examples"][:5]
            answers_path = root / "answers.json"
            _write_json(
                answers_path,
                {example["id"]: f"answer-{index}" for index, example in enumerate(examples)},
            )
            output_path = root / "ranked_qa.json"
            _run_reader(
                [
                    "--dataset",
                    "hotpotqa",
                    "--dataset-path",
                    str(dataset_path),
                    "--rankings-path",
                    str(rankings_path),
                    "--answers-path",
                    str(answers_path),
                    "--max-queries",
                    "5",
                    "--backend",
                    "mock",
                    "--output",
                    str(output_path),
                ]
            )
            evaluated = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(
                set(evaluated["predictions"]),
                {*eval_shared_pool_and_cross_encoder.METHODS, "gold_oracle"},
            )
            self.assertEqual(len(evaluated["predictions"]["cross_encoder"]), 5)

    def test_interruption_resume_matches_fresh_predictions_without_duplicates(self):
        class InterruptingReader:
            def __init__(self):
                self.calls = 0

            def generate(self, prompt, *, example, passages, gold_answers):
                del prompt, example, passages, gold_answers
                self.calls += 1
                if self.calls == 5:
                    raise RuntimeError("simulated interruption")
                return "Answer: answer-0"

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_path, retrieval_path, annotations_path, answers_path = _tiny_inputs(root)
            interrupted_output = root / "interrupted.json"
            common_args = [
                "--dataset",
                "hotpotqa",
                "--dataset-path",
                str(dataset_path),
                "--retrieval-path",
                str(retrieval_path),
                "--annotations-path",
                str(annotations_path),
                "--answers-path",
                str(answers_path),
                "--backend",
                "mock",
                "--checkpoint-every",
                "1",
            ]
            with patch.object(
                eval_qa_reader, "build_reader", return_value=InterruptingReader()
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                    _run_reader([*common_args, "--output", str(interrupted_output)])
            checkpoint = json.loads(interrupted_output.read_text(encoding="utf-8"))
            self.assertEqual(len(checkpoint["predictions"]["bge"]), 1)

            _run_reader([*common_args, "--output", str(interrupted_output)])
            resumed = json.loads(interrupted_output.read_text(encoding="utf-8"))
            fresh_output = root / "fresh.json"
            _run_reader([*common_args, "--output", str(fresh_output)])
            fresh = json.loads(fresh_output.read_text(encoding="utf-8"))
            for method in resumed["predictions"]:
                for query_id, row in resumed["predictions"][method].items():
                    row.pop("elapsed_seconds")
                    fresh["predictions"][method][query_id].pop("elapsed_seconds")
            self.assertEqual(resumed["predictions"], fresh["predictions"])
            for method, predictions in resumed["predictions"].items():
                self.assertEqual(len(predictions), 3)
                self.assertEqual(len(set(predictions)), 3)
                self.assertEqual(resumed["timing"][method]["num_queries"], 3)
            self.assertEqual(list(root.glob(".interrupted.json.*.tmp")), [])

    def test_real_backend_rejects_missing_gold_answers_before_loading_reader(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_path, retrieval_path, annotations_path, _ = _tiny_inputs(root)
            output_path = root / "should_not_exist.json"
            with patch(
                "sys.argv",
                [
                    "eval_qa_reader.py",
                    "--dataset-path",
                    str(dataset_path),
                    "--retrieval-path",
                    str(retrieval_path),
                    "--annotations-path",
                    str(annotations_path),
                    "--backend",
                    "ollama",
                    "--output",
                    str(output_path),
                ],
            ):
                with self.assertRaisesRegex(ValueError, "--answers-path"):
                    eval_qa_reader.main()
            self.assertFalse(output_path.exists())

    def test_mock_without_answers_marks_synthetic_gold_source(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            dataset_path, retrieval_path, annotations_path, _ = _tiny_inputs(root)
            dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
            for example in dataset["examples"]:
                example.pop("answer", None)
            _write_json(dataset_path, dataset)
            output_path = root / "synthetic.json"
            _run_reader(
                [
                    "--dataset-path",
                    str(dataset_path),
                    "--retrieval-path",
                    str(retrieval_path),
                    "--annotations-path",
                    str(annotations_path),
                    "--backend",
                    "mock",
                    "--output",
                    str(output_path),
                ]
            )
            result = json.loads(output_path.read_text(encoding="utf-8"))
            self.assertEqual(result["configuration"]["gold_source"], "synthetic_mock")


if __name__ == "__main__":
    unittest.main()
