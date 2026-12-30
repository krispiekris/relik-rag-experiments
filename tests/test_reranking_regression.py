import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import sweep_bridge_offline


ROOT = Path(__file__).resolve().parents[1]
RETRIEVAL_PATH = ROOT / "results/2wiki_retrieval_dev500_alpha_0.10.json"
ANNOTATIONS_PATH = ROOT / "data/2wiki_relik_annotations_1000.json"
SAVED_SWEEP_PATH = ROOT / "results/2wiki_combined_seed2_2wiki_dev_500.json"
LOSS_ANALYSIS_PATH = ROOT / "results/multi_entity_r2_loss_analysis.json"


class RerankingRegressionTests(unittest.TestCase):
    def run_sweep(self, example, annotation, *, mode, seed_k=1, beta=0.15):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            retrieval_path = temp_path / "retrieval.json"
            annotations_path = temp_path / "annotations.json"
            output_path = temp_path / "output.json"
            retrieval_path.write_text(
                json.dumps({"results": [example]}), encoding="utf-8"
            )
            annotations_path.write_text(
                json.dumps({example["id"]: annotation}), encoding="utf-8"
            )
            argv = [
                "sweep_bridge_offline.py",
                "--retrieval-json",
                str(retrieval_path),
                "--relik-cache",
                str(annotations_path),
                "--num-examples",
                "1",
                "--mode",
                mode,
                "--seed-k",
                str(seed_k),
                "--betas",
                str(beta),
                "--top-k",
                "1",
                "--output",
                str(output_path),
            ]
            with (
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                sweep_bridge_offline.main()
            return json.loads(output_path.read_text(encoding="utf-8"))["results"][0]

    @staticmethod
    def synthetic_example(ranking, scores, gold_titles):
        return {
            "id": "synthetic",
            "gold_titles": gold_titles,
            "semantic_ranking": ranking,
            "semantic_scores": scores,
        }

    def test_normalization_casefolds_and_collapses_whitespace(self):
        self.assertEqual(
            sweep_bridge_offline.norm("  STRAẞE \n  OF\t  DREAMS "),
            "strasse of dreams",
        )

    def test_equal_post_boost_scores_preserve_semantic_order(self):
        row = self.run_sweep(
            self.synthetic_example(
                ["New   York", "Other"],
                {"New   York": 0.65, "Other": 0.8},
                ["New   York"],
            ),
            {"query_entities": [" new york "], "document_entities": {}},
            mode="title_1hop",
        )
        self.assertEqual(row["recall@1"], 1.0)

    def test_seed_document_does_not_bridge_to_itself(self):
        row = self.run_sweep(
            self.synthetic_example(
                ["Seed Doc", "Gold Doc"],
                {"Seed Doc": 0.8, "Gold Doc": 0.9},
                ["Gold Doc"],
            ),
            {
                "query_entities": [],
                "document_entities": {"Seed Doc": ["  SEED   DOC "]},
            },
            mode="bridge_2hop",
        )
        self.assertEqual(row["recall@1"], 1.0)

    def test_title_1hop_matches_normalized_query_entity(self):
        row = self.run_sweep(
            self.synthetic_example(
                ["Other", "New York"],
                {"Other": 0.8, "New York": 0.7},
                ["New York"],
            ),
            {"query_entities": ["  new   york "], "document_entities": {}},
            mode="title_1hop",
        )
        self.assertEqual(row["recall@1"], 1.0)

    def test_bridge_matches_normalized_entity_from_top_seed(self):
        row = self.run_sweep(
            self.synthetic_example(
                ["Seed Doc", "Mixed CASE", "Other"],
                {"Seed Doc": 0.8, "Mixed CASE": 0.7, "Other": 0.6},
                ["Mixed CASE"],
            ),
            {
                "query_entities": [],
                "document_entities": {"Seed Doc": ["  mIxEd   case "]},
            },
            mode="bridge_2hop",
        )
        self.assertEqual(row["recall@1"], 1.0)

    def test_combined_dev500_matches_saved_seed2_beta015_aggregate(self):
        saved = json.loads(SAVED_SWEEP_PATH.read_text(encoding="utf-8"))
        saved_row = next(row for row in saved["results"] if row["beta"] == 0.15)

        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "sweep.json"
            argv = [
                "sweep_bridge_offline.py",
                "--retrieval-json",
                str(RETRIEVAL_PATH),
                "--relik-cache",
                str(ANNOTATIONS_PATH),
                "--num-examples",
                "500",
                "--mode",
                "combined",
                "--seed-k",
                "2",
                "--betas",
                "0.150",
                "--top-k",
                "2",
                "--output",
                str(output_path),
            ]
            with (
                patch.object(sys, "argv", argv),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                sweep_bridge_offline.main()
            actual = json.loads(output_path.read_text(encoding="utf-8"))["results"][0]

        self.assertAlmostEqual(actual["recall@2"], 0.8165, delta=1e-12)
        self.assertEqual(
            (actual["wins@2"], actual["losses@2"], actual["ties@2"]),
            (136, 19, 345),
        )
        self.assertEqual(actual["recall@2"], saved_row["recall@2"])
        self.assertEqual(
            (actual["wins@2"], actual["losses@2"], actual["ties@2"]),
            (
                saved_row["wins@2"],
                saved_row["losses@2"],
                saved_row["ties@2"],
            ),
        )

    def test_multi_entity_analysis_has_expected_keys_and_nonempty_buckets(self):
        analysis = json.loads(LOSS_ANALYSIS_PATH.read_text(encoding="utf-8"))
        self.assertIn("datasets", analysis)
        self.assertIn("two_hop_rescue", analysis)

        bucket_groups = [
            dataset["buckets"] for dataset in analysis["datasets"].values()
        ]
        bucket_groups.append(analysis["overall"]["buckets"])
        for buckets in bucket_groups:
            self.assertTrue(buckets)
            self.assertTrue(all(bucket["count"] > 0 for bucket in buckets))


if __name__ == "__main__":
    unittest.main()
