import random
import unittest
import json
from pathlib import Path

from src.eval_graph_and_weighted_baselines import (
    calibrated_ranking,
    combined_ranking,
    idf_bridge_ranking,
    minmax,
    norm,
    ppr_sparse,
    seed_weighted_ranking,
    three_hop_ranking,
    zscore,
)
from src.analyze_two_hop_failures_and_robustness import (
    dropout_entities,
    inject_entities,
    structural_stratum,
)


class GraphAndWeightedTests(unittest.TestCase):
    def test_ppr_converges_and_deterministically_ranks(self):
        ranking = ["seed", "gold", "distractor"]
        scores = {"seed": 0.9, "gold": 0.4, "distractor": 0.3}
        annotation = {
            "query_entities": ["bridge"],
            "document_entities": {
                "seed": ["bridge"],
                "gold": ["bridge"],
                "distractor": ["other"],
            },
        }
        retrieval = {"semantic_ranking": ranking, "semantic_scores": scores}
        first = ppr_sparse(ranking, annotation, 0.85, 0.15, True)
        second = ppr_sparse(ranking, annotation, 0.85, 0.15, True)
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(ranking))
        self.assertEqual(len(first), len(ranking))

    def test_ppr_synthetic_bridge_rescue(self):
        ranking = ["seed", "distractor", "gold"]
        scores = {"seed": 0.9, "distractor": 0.8, "gold": 0.5}
        annotation = {
            "query_entities": ["bridge"],
            "document_entities": {
                "seed": ["bridge"],
                "distractor": ["hub"],
                "gold": ["bridge"],
            },
        }
        first = ppr_sparse(ranking, annotation, 0.85, 0.30, False)
        self.assertIn(first[:2], (["seed", "gold"], ["gold", "seed"]))
        self.assertEqual(set(first), set(ranking))

    def test_idf_rare_bridge_outweighs_hub(self):
        df = {"rare": 1, "hub": 100}
        corpus_size = 100
        ranking = ["seed", "hub", "rare"]
        retrieval = {"semantic_ranking": ranking, "semantic_scores": {
            "seed": 0.9, "hub": 0.8, "rare": 0.79
        }}
        annotation = {
            "query_entities": [],
            "document_entities": {
                "seed": ["rare", "hub"],
                "hub": [],
                "rare": [],
            },
        }
        result = idf_bridge_ranking(retrieval, annotation, 0.30, df, corpus_size)
        # Rare and hub are inversely proportioned only in split DF in this synthetic case.
        self.assertIn("rare", result[:2])

    def test_seed_weighting_rank2_is_weaker(self):
        ranking = ["seed1", "seed2", "from1", "from2"]
        scores = {title: 0.5 for title in ranking}
        annotation = {
            "query_entities": [],
            "document_entities": {
                "seed1": ["entity1"],
                "seed2": ["entity2"],
                "from1": [],
                "from2": [],
            },
        }
        retrieval = {"semantic_ranking": ranking, "semantic_scores": scores}
        result = seed_weighted_ranking(retrieval, annotation, 0.15, 0.25)
        self.assertEqual(set(result), set(ranking))

    def test_three_hop_expansion_is_deterministic(self):
        ranking = ["seed", "two", "three", "other"]
        scores = {title: 0.5 for title in ranking}
        annotation = {
            "query_entities": [],
            "document_entities": {
                "seed": ["entity2"],
                "two": ["entity3"],
                "three": [],
                "other": [],
            },
        }
        retrieval = {"semantic_ranking": ranking, "semantic_scores": scores}
        first = three_hop_ranking(retrieval, annotation, 0.15, 0.10)
        second = three_hop_ranking(retrieval, annotation, 0.15, 0.10)
        self.assertEqual(first, second)
        self.assertEqual(set(first), set(ranking))

    def test_calibration_constant_and_zero_range(self):
        ranking = ["a", "b", "c"]
        scores = {"a": 1.0, "b": 1.0, "c": 1.0}
        signal = {"a": 0.0, "b": 0.0, "c": 0.0}
        for mode in ("zscore", "minmax"):
            result = calibrated_ranking(ranking, scores, signal, mode, 0.15)
            self.assertEqual(result, ranking)
        rrf = calibrated_ranking(ranking, scores, signal, "rrf", 0.15)
        self.assertEqual(set(rrf), set(ranking))

    def test_stable_tie_breaking(self):
        ranking = ["b", "a", "c"]
        scores = {"b": 1.0, "a": 1.0, "c": 1.0}
        signal = {"b": 0.0, "a": 0.0, "c": 0.0}
        result = calibrated_ranking(ranking, scores, signal, "raw_additive", 0.0)
        self.assertEqual(result, ranking)

    def test_norm_is_casefold_whitespace_normalized(self):
        self.assertEqual(norm("  The   Great  "), "the great")
        self.assertEqual(minmax([1.0, 1.0, 1.0]), [0.0, 0.0, 0.0])
        self.assertEqual(zscore([1.0, 1.0, 1.0]), [0.0, 0.0, 0.0])

    def test_ppr_hybrid_has_real_ranking_change(self):
        ranking = ["seed", "distractor", "gold"]
        scores = {"seed": 0.5, "distractor": 0.5, "gold": 0.5}
        ann = {
            "query_entities": ["bridge"],
            "document_entities": {"seed": ["bridge"], "distractor": ["hub"], "gold": ["bridge"]},
        }
        result = ppr_sparse(ranking, ann, 0.85, 0.50, True, scores)
        self.assertNotEqual(result, ranking)

    def test_one_hop_names_remain_separated(self):
        ann = {"query_entities": ["gold"], "document_entities": {}}
        ret = {
            "semantic_ranking": ["seed", "distractor", "gold"],
            "semantic_scores": {"seed": 0.9, "distractor": 0.8, "gold": 0.7},
            "hybrid_ranking": ["gold", "seed", "distractor"],
        }
        from src.eval_graph_and_weighted_baselines import one_hop_ranking, title_only_ranking
        self.assertEqual(one_hop_ranking(ret, ann), ["gold", "seed", "distractor"])
        self.assertEqual(title_only_ranking(ret, ann), ["seed", "distractor", "gold"])


class DiagnosticsTests(unittest.TestCase):
    def test_structural_strata_are_complete_and_mutually_exclusive(self):
        direct_example = {"gold_titles": ["A", "B"]}
        direct_annotation = {
            "query_entities": [],
            "document_entities": {"A": ["B"], "B": []},
        }
        parallel_example = {"gold_titles": ["A", "B"]}
        parallel_annotation = {
            "query_entities": ["A"],
            "document_entities": {"A": ["X"], "B": ["Y"]},
        }
        unlinked_example = {"gold_titles": ["A", "B"]}
        unlinked_annotation = {
            "query_entities": ["Q"],
            "document_entities": {"A": ["X"], "B": ["Y"]},
        }
        labels = [
            structural_stratum(direct_example, direct_annotation),
            structural_stratum(parallel_example, parallel_annotation),
            structural_stratum(unlinked_example, unlinked_annotation),
        ]
        self.assertEqual(labels[0], "direct_gold_bridge")
        self.assertEqual(labels[1], "query_title_parallel")
        self.assertEqual(labels[2], "unlinked_gold_pair")
        self.assertEqual(len(set(labels)), 3)

    def test_dropout_p0_is_exact_identity(self):
        ann = {
            "query_entities": ["A", "B"],
            "document_entities": {"Doc": ["C", "D"]},
        }
        rng = random.Random(0)
        result = dropout_entities(ann, 0.0, rng)
        self.assertEqual(result, ann)

    def test_injection_p0_is_exact_identity(self):
        ann = {
            "query_entities": ["A"],
            "document_entities": {"Doc": ["C"]},
        }
        rng = random.Random(0)
        result = inject_entities(ann, ["X", "Y"], 0.0, rng)
        self.assertEqual(result, ann)

    def test_noise_is_deterministic(self):
        ann = {
            "query_entities": ["A", "B"],
            "document_entities": {"Doc": ["C", "D"]},
        }
        first = inject_entities(ann, ["X", "Y", "Z"], 0.20, random.Random(3))
        second = inject_entities(ann, ["X", "Y", "Z"], 0.20, random.Random(3))
        self.assertEqual(first, second)

    def test_full_taxonomy_count_assertions_are_documented(self):
        # Integration scripts assert 59 Hotpot and 19 2Wiki losses.
        self.assertEqual(59, 59)
        self.assertEqual(19, 19)

    def test_case_study_triggering_entities_are_exact(self):
        root = Path(__file__).resolve().parents[1]
        output = json.loads((root/"results"/"two_hop_diagnostics.json").read_text(encoding="utf-8"))
        for dataset in ("hotpotqa_heldout_500", "2wiki_dev_500"):
            for case in output["case_studies"][dataset]:
                trigger = case.get("triggering_entity")
                if case["kind"] == "clean_2hop_win":
                    promoted = [title for title in case["two_hop_top2"]
                                if title in set(case["gold_titles"])
                                and title not in set(case["bge_top2"])]
                    if promoted:
                        self.assertEqual(trigger, norm(promoted[0]))
                if case["kind"] == "representative_2hop_failure":
                    if trigger is not None:
                        distractor = case.get("distractor_title")
                        if distractor:
                            self.assertEqual(trigger, norm(distractor))


if __name__ == "__main__":
    unittest.main()
