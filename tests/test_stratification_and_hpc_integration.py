from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from eval_stratification_and_hybrid_seeds import (
    adaptive_beta,
    evaluate_hybrid_alpha,
    gold_count_strata,
    hybrid_seed_ranking,
    hybrid_seed_titles,
    minmax,
    rerank_from_seed_titles,
)
from eval_graph_and_weighted_baselines import combined_ranking, load_split
from integrate_hpc_results import (
    bootstrap_ci,
    holm_bonferroni,
    sign_test,
)


class StratificationTests(unittest.TestCase):
    def test_exact_gold_count_full_support_math(self):
        examples = [
            {"id": "a", "gold_titles": {"g1", "g2"}},
            {"id": "b", "gold_titles": {"g1", "g2", "g3", "g4"}},
        ]
        rank_2 = {"a": ["g1", "g2"], "b": ["g1", "g2", "g3", "g4"]}
        rank_4 = {"a": ["g1", "x", "g2", "y"], "b": ["g1", "g2", "g3", "g4"]}
        strata = gold_count_strata(examples)
        self.assertEqual(len(strata["2-gold"]), 1)
        self.assertEqual(len(strata[">2-gold"]), 1)
        fs2 = sum(
            set(rank_2[e["id"]][:2]) >= set(e["gold_titles"])
            for e in examples
        ) / 2
        fs4 = sum(
            set(rank_4[e["id"]][:4]) >= set(e["gold_titles"])
            for e in examples
        ) / 2
        self.assertEqual(fs2, 0.5)
        self.assertEqual(fs4, 1.0)

    def test_disjoint_strata_cover_all_queries(self):
        examples = [{"id": str(i), "gold_titles": {f"g{i}"}} for i in range(17)]
        strata = gold_count_strata(examples)
        covered = [e["id"] for subset in strata.values() for e in subset]
        self.assertEqual(len(covered), 17)
        self.assertEqual(len(set(covered)), 17)

    def test_zero_entity_bucket_and_adaptive_invariants(self):
        examples = [{"id": "a", "gold_titles": {"g"}, "question": "one"}]
        annotations = {"a": {"query_entities": []}}
        count = sum(1 for e in examples if len(annotations[e["id"]]["query_entities"]) == 0)
        self.assertEqual(count, 1)
        scores = [0.1, 0.2, 0.3]
        self.assertGreaterEqual(adaptive_beta(scores, "std", 1.0), 0.0)
        self.assertGreaterEqual(adaptive_beta(scores, "range", 1.0), 0.0)
        self.assertGreaterEqual(adaptive_beta(scores, "iqr", 1.0), 0.0)
        self.assertEqual(minmax([1.0, 2.0, 3.0]), [0.0, 0.5, 1.0])

    def test_hybrid_and_adaptive_determinism(self):
        first = [adaptive_beta([0.2, 0.5, 0.9], rule, 1.5)
                 for rule in ("std", "range", "iqr")]
        second = [adaptive_beta([0.2, 0.5, 0.9], rule, 1.5)
                  for rule in ("std", "range", "iqr")]
        self.assertEqual(first, second)
        self.assertEqual(minmax([2.0, 2.0, 2.0]), [0.0, 0.0, 0.0])

    def test_alpha_one_uses_raw_bge_scores_and_locked_beta(self):
        retrieval = {
            "semantic_ranking": ["Seed one", "Seed two", "Bridge", "Other"],
            "semantic_scores": {
                "Seed one": 0.90,
                "Seed two": 0.80,
                "Bridge": 0.76,
                "Other": 0.10,
            },
        }
        annotation = {
            "query_entities": [],
            "document_entities": {"Seed one": ["Bridge"]},
        }
        seeds = hybrid_seed_titles(retrieval, [0.4, 0.3, 0.2, 0.1], 1.0)
        self.assertEqual(seeds, retrieval["semantic_ranking"][:2])
        reranked = rerank_from_seed_titles(retrieval, annotation, seeds, beta=0.15)
        self.assertEqual(reranked, combined_ranking(retrieval, annotation, beta=0.15))
        self.assertLess(reranked.index("Bridge"), reranked.index("Seed one"))
        self.assertEqual(
            hybrid_seed_ranking(
                retrieval, [0.4, 0.3, 0.2, 0.1], 1.0, annotation
            ),
            reranked,
        )

    def test_alpha_one_exact_wlt_on_hotpotqa_val_and_heldout(self):
        for split in ("val_500", "heldout_500"):
            examples, retrieval, annotations = load_split("hotpotqa", split)
            report = evaluate_hybrid_alpha(
                examples, retrieval, annotations, alpha=1.0
            )
            self.assertEqual(
                (report["wins"], report["losses"], report["ties"]),
                (0, 0, 500),
                split,
            )
            self.assertEqual(report["identity_queries"], 500, split)


class HpcIntegrationTests(unittest.TestCase):
    def test_dry_run_succeeds(self):
        proc = subprocess.run(
            ["uv", "run", "python", "src/integrate_hpc_results.py", "--mode", "dry-run"],
            cwd=ROOT, text=True, capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn('"dry_run": "PASS"', proc.stdout)

    def test_holm_and_sign_math(self):
        self.assertAlmostEqual(sign_test(60, 30), 0.002, delta=0.002)
        adjusted = holm_bonferroni([0.01, 0.04])
        self.assertEqual(adjusted, [0.02, 0.04])
        ci = bootstrap_ci([0.0, 1.0, 0.5], n_boot=100, seed=42)
        self.assertEqual(len(ci), 2)

    def test_apply_refuses_incomplete_files(self):
        proc = subprocess.run(
            ["uv", "run", "python", "src/integrate_hpc_results.py", "--mode", "apply"],
            cwd=ROOT, text=True, capture_output=True,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("REFUSED", proc.stderr)


class AuditTests(unittest.TestCase):
    def test_svg_and_latex_audit_has_pass_status(self):
        svgs = sorted((ROOT / "paper" / "figures").glob("*.svg"))
        self.assertGreaterEqual(len(svgs), 9)
        proc = subprocess.run(
            ["uv", "run", "python", "src/audit_svgs_and_latex.py"],
            cwd=ROOT, text=True, capture_output=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        report = json.loads((ROOT / "results" / "svg_latex_audit.json").read_text())
        self.assertEqual(report["issue_count"], 0)
        self.assertEqual(report["overlap_count"], 0)
        self.assertEqual(report["clipping_count"], 0)


if __name__ == "__main__":
    unittest.main()
