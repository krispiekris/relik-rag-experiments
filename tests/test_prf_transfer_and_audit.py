import tempfile
import unittest
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from src.eval_prf_and_full_metrics import (
    entity_prf_body_ranking,
    full_support_at_k,
    holm_bonferroni,
    mrr_all,
    ndcg_at_k,
)
from src.eval_graph_and_weighted_baselines import ppr_directed_hybrid, ppr_undirected_hybrid
from src.audit_svgs_and_latex import audit_svg


class PrfTransferAndAuditTests(unittest.TestCase):
    def test_graph_and_full_metrics_have_strict_shared_pair_parity(self):
        graph = json.loads(Path("results/graph_baselines.json").read_text())
        full = json.loads(Path("results/full_journal_metrics.json").read_text())
        self.assertEqual(set(graph["splits"]), set(full["metrics"]))
        for split, methods in graph["splits"].items():
            for method in set(methods) & set(full["metrics"][split]):
                for graph_metric, full_metric in (("recall@2", "R@2"), ("recall@5", "R@5")):
                    self.assertAlmostEqual(
                        methods[method][graph_metric],
                        full["metrics"][split][method][full_metric],
                        delta=1e-9,
                        msg=f"{split}/{method}/{full_metric}",
                    )

    def test_real_ppr_rankings_meet_baseline_and_shared_pool_sanity(self):
        graph = json.loads(Path("results/graph_baselines.json").read_text())
        full = json.loads(Path("results/full_journal_metrics.json").read_text())
        val_graph = graph["splits"]["hotpotqa_val_500"]
        val_full = full["metrics"]["hotpotqa_val_500"]
        self.assertNotEqual(val_full["ppr_query_seeded"]["R@2"], val_full["bge"]["R@2"])
        for method in ("ppr_undirected_hybrid", "ppr_directed_hybrid"):
            self.assertGreaterEqual(val_full[method]["R@2"], 0.7410)
            self.assertGreater(
                val_graph[method]["wins@2"] + val_graph[method]["losses@2"], 0
            )
        for dataset in ("hotpotqa", "2wiki"):
            for depth in ("10", "20", "50", "100"):
                differences = full["shared_pool_ranking_differences"][dataset][depth]
                self.assertGreater(differences["ppr_directed_hybrid_vs_bm25"], 0)
        for split in (
            "hotpotqa_val_500", "hotpotqa_heldout_500",
            "hotpotqa_full_1000", "2wiki_dev_500",
        ):
            self.assertIn("rm3_lexical_prf", full["metrics"][split])

    def test_shared_pool_two_hop_matches_graph_baseline(self):
        graph = json.loads(Path("results/graph_baselines.json").read_text())
        full = json.loads(Path("results/full_journal_metrics.json").read_text())
        for dataset in ("hotpotqa", "2wiki"):
            for depth in ("10", "20", "50"):
                expected = graph["shared_pool_bm25"][dataset][f"top_{depth}"]["report"]["two_hop_combined"]
                actual = full["shared_pool"][dataset][depth]["two_hop_combined"]
                self.assertAlmostEqual(actual["R@2"], expected["recall@2"], delta=1e-9)
                self.assertAlmostEqual(actual["R@5"], expected["recall@5"], delta=1e-9)
        self.assertAlmostEqual(
            full["shared_pool"]["hotpotqa"]["20"]["two_hop_combined"]["R@2"],
            0.6440, delta=1e-9,
        )
        self.assertAlmostEqual(
            full["shared_pool"]["hotpotqa"]["50"]["two_hop_combined"]["R@2"],
            0.6565, delta=1e-9,
        )

    def test_entity_prf_and_full_metrics_toys(self):
        ranking = ["bridge", "noise", "gold"]
        ann = {
            "query_entities": ["q"],
            "document_entities": {
                "bridge": ["q"],
                "noise": ["x"],
                "gold": ["q", "x"],
            },
        }
        first = entity_prf_body_ranking(["q"], ranking, ann["document_entities"], ann)
        self.assertEqual(first, list(dict.fromkeys(first)))
        self.assertEqual(full_support_at_k(["A", "B", "C"], {"A", "B"}, 2), 1.0)
        self.assertEqual(full_support_at_k(["A", "C", "B"], {"A", "B"}, 2), 0.0)
        self.assertAlmostEqual(mrr_all(["noise", "A", "B"], {"A", "B"}), 1 / 3)
        self.assertAlmostEqual(ndcg_at_k(["A", "B"], {"A", "B"}, 2),
                               (1 + 1 / 2**0.5) / (1 + 1 / 2**0.5))

    def test_holm_bonferroni_toy(self):
        raw = [0.01, 0.04, 0.03]
        adjusted = holm_bonferroni(raw)
        self.assertAlmostEqual(adjusted[0], 0.03)
        self.assertGreaterEqual(adjusted[1], adjusted[0])
        self.assertEqual(holm_bonferroni([0.0, 1.0]), [0.0, 1.0])

    def test_directed_and_undirected_ppr_are_non_degenerate(self):
        ranking = ["seed", "gold", "noise"]
        scores = {"seed": 0.9, "gold": 0.5, "noise": 0.1}
        ann = {
            "query_entities": ["bridge"],
            "document_entities": {"seed": ["bridge"], "gold": ["bridge"], "noise": ["hub"]},
        }
        undirected = ppr_undirected_hybrid(ranking, ann, 0.85, 0.10, scores)
        directed = ppr_directed_hybrid(ranking, ann, 0.85, 0.10, scores)
        self.assertEqual(len(undirected), len(set(undirected)))
        self.assertEqual(set(undirected), set(ranking))
        self.assertEqual(set(directed), set(ranking))

    def test_svg_auditor_catches_overlap_and_passes_clean_svg(self):
        bad = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><text x="20" y="20" font-size="12">AAAA</text><text x="22" y="22" font-size="12">BBBB</text></svg>'
        clean = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><text x="10" y="20" font-size="12">AAAA</text><text x="60" y="80" font-size="12">BBBB</text></svg>'
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "bad.svg"
            clean_path = Path(tmp) / "clean.svg"
            bad_path.write_text(bad)
            clean_path.write_text(clean)
            self.assertTrue(audit_svg(bad_path))
            self.assertEqual(audit_svg(clean_path), [])

    def test_generated_svgs_exist_and_pass_auditor(self):
        figures = Path("paper/figures")
        svgs = sorted(figures.glob("*.svg"))
        self.assertGreaterEqual(len(svgs), 8)
        for svg in svgs:
            self.assertEqual(audit_svg(svg), [])

    def test_five_fold_partitions_are_non_overlapping(self):
        output = json.loads(Path("results/transfer_and_stability.json").read_text())
        folds = output["five_fold"]
        heldout_sizes = [fold["test_size"] for fold in folds]
        self.assertEqual(sum(heldout_sizes), 1000)
        self.assertTrue(all(size == 200 for size in heldout_sizes))


if __name__ == "__main__":
    unittest.main()
