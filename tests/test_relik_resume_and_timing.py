import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import compute_relik


ROOT = Path(__file__).resolve().parents[1]


class MockRelik:
    def __init__(self, fail_on_call=None):
        self.calls = 0
        self.fail_on_call = fail_on_call

    def __call__(self, text):
        self.calls += 1
        if self.calls == self.fail_on_call:
            raise RuntimeError("simulated inference interruption")
        return SimpleNamespace(spans=[SimpleNamespace(label=f"entity:{text}")])


def examples(count=3):
    return [
        {
            "id": f"example-{index}",
            "question": f"question {index}",
            "gold_titles": [f"doc-{index}-a"],
            "documents": [
                {"title": f"doc-{index}-a", "text": f"text {index} a"},
                {"title": f"doc-{index}-b", "text": f"text {index} b"},
            ],
        }
        for index in range(count)
    ]


class RelikResumeAndTimingTests(unittest.TestCase):
    def run_annotations(self, examples_to_process, annotations, model, root):
        return compute_relik.annotate_examples(
            examples_to_process,
            annotations,
            model,
            root / "annotations.json",
            root / "annotations_timing.json",
            checkpoint_interval=1,
            requested_device="cpu",
        )

    def test_fresh_run_writes_annotation_cache_and_timing_sidecar(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            annotation_cache = {}
            self.run_annotations(examples(), annotation_cache, MockRelik(), root)

            saved_cache = compute_relik.load_json(root / "annotations.json")
            self.assertEqual(set(saved_cache), {f"example-{i}" for i in range(3)})
            for entry in saved_cache.values():
                self.assertEqual(
                    set(entry), {"question", "query_entities", "document_entities"}
                )
                self.assertEqual(len(entry["query_entities"]), 1)
                self.assertEqual(len(entry["document_entities"]), 2)

            timing = compute_relik.load_json(root / "annotations_timing.json")
            self.assertEqual(len(timing["runs"]), 1)
            record = timing["runs"][0]
            self.assertEqual(record["device"], "cpu")
            self.assertEqual(record["queries_processed"], 3)
            self.assertEqual(record["total_documents_linked"], 6)
            self.assertIn("peak_process_rss_bytes", record)
            self.assertIn("median_seconds_per_query", record)

    def test_interruption_then_resume_processes_only_remaining_ids(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            annotation_cache = {}
            first_model = MockRelik(fail_on_call=4)
            with self.assertRaisesRegex(RuntimeError, "simulated"):
                self.run_annotations(examples(), annotation_cache, first_model, root)

            after_interruption = compute_relik.load_json(root / "annotations.json")
            self.assertEqual(list(after_interruption), ["example-0"])
            resume_model = MockRelik()
            self.run_annotations(examples(), after_interruption, resume_model, root)

            saved_bytes = (root / "annotations.json").read_text(encoding="utf-8")
            saved_cache = json.loads(
                saved_bytes, object_pairs_hook=compute_relik._reject_duplicate_keys
            )
            self.assertEqual(set(saved_cache), {f"example-{i}" for i in range(3)})
            self.assertEqual(resume_model.calls, 6)
            self.assertTrue(
                all(
                    set(entry) == {
                        "question",
                        "query_entities",
                        "document_entities",
                    }
                    for entry in saved_cache.values()
                )
            )
            runs = compute_relik.load_json(root / "annotations_timing.json")["runs"]
            self.assertEqual([run["queries_processed"] for run in runs], [1, 2])

    def test_failed_atomic_replace_preserves_existing_cache(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            annotations_path = root / "annotations.json"
            timing_path = root / "annotations_timing.json"
            existing = {
                "example-0": {
                    "question": "question 0",
                    "query_entities": ["cached"],
                    "document_entities": {
                        "doc-0-a": ["cached"],
                        "doc-0-b": ["cached"],
                    },
                }
            }
            compute_relik.write_json_atomic(annotations_path, existing)
            original_bytes = annotations_path.read_bytes()
            expected_existing = json.loads(json.dumps(existing))
            real_replace = os.replace

            def fail_cache_replace(source, destination):
                if Path(destination) == annotations_path:
                    raise OSError("simulated checkpoint failure")
                return real_replace(source, destination)

            with patch(
                "src.compute_relik.os.replace", side_effect=fail_cache_replace
            ):
                with self.assertRaisesRegex(OSError, "simulated checkpoint"):
                    compute_relik.annotate_examples(
                        [examples(2)[1]],
                        existing,
                        MockRelik(),
                        annotations_path,
                        timing_path,
                        checkpoint_interval=1,
                        requested_device="cpu",
                    )

            self.assertEqual(annotations_path.read_bytes(), original_bytes)
            self.assertEqual(
                compute_relik.load_json(annotations_path), expected_existing
            )
            self.assertEqual(list(root.glob(".annotations.json.*.tmp")), [])
            self.assertEqual(len(compute_relik.load_json(timing_path)["runs"]), 1)

    def test_partial_cached_entry_is_recomputed(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            partial_entry = {
                "question": "question 0",
                "query_entities": ["stale"],
                "document_entities": {"doc-0-a": ["stale"]},
            }
            cache = {"example-0": partial_entry}
            self.assertEqual(
                compute_relik.annotation_status(examples(1)[0], partial_entry),
                "partial",
            )
            model = MockRelik()
            self.run_annotations(examples(1), cache, model, root)
            self.assertEqual(model.calls, 3)
            self.assertEqual(len(cache["example-0"]["document_entities"]), 2)

    def test_real_cache_audit_is_read_only_and_has_no_duplicate_keys(self):
        dataset_path = ROOT / "data/2wiki_dev_1000.json"
        annotations_path = ROOT / "data/2wiki_relik_annotations_1000.json"
        original_bytes = annotations_path.read_bytes()
        # Strict object_pairs_hook rejects duplicate keys at any nesting level.
        cache = compute_relik.load_json(annotations_path)
        dataset = compute_relik.load_json(dataset_path)
        report = compute_relik.cache_report(dataset["examples"], cache)
        with contextlib.redirect_stdout(io.StringIO()):
            audited_report = compute_relik.inspect_cache(dataset_path, annotations_path)
        self.assertEqual(report, audited_report)
        self.assertEqual(report["total_dataset_ids"], 1000)
        self.assertEqual(len(report["complete_ids"]), 656)
        self.assertEqual(report["partial_ids"], [])
        self.assertEqual(report["corrupt_ids"], [])
        self.assertEqual(len(report["remaining_ids"]), 344)
        self.assertEqual(annotations_path.read_bytes(), original_bytes)


if __name__ == "__main__":
    unittest.main()
