# Reviewer #2 Defense Matrix

| # | Anticipated objection | Defense / evidence |
|---|---|---|
| 1 | Canonical title matching leaks Gold titles. | Titles are only used as graph entities in the offline annotation maps; exact gold-title overlap is never injected. See `combined_ranking` and the title-masking robustness script. |
| 2 | Entity PRF would do the same thing. | Entity-PRF body uses unstructured document-entity overlap, while two-hop requires normalized canonical title matches. See `entity_prf_body` vs. `two_hop_combined` in `full_journal_metrics.json`. |
| 3 | RM3 makes this an unfair PRF comparison. | RM3 is BM25 unigram feedback with fixed lexical corpora and zero LLM calls. Tuned only on Hotpot val-500. |
| 4 | PPR baselines are not fair. | Undirected and directed PPR use separate val-tuned damping/gamma, top-2 seed, and query entity seeds; no duplicate PPR row remains. |
| 5 | HippoRAG/PPR-style graph should outperform. | The directed PPR implementation mirrors passage-to-mentioned-entity and entity-to-canonical-title edges; the deterministic method avoids dense graph iterative cost. |
| 6 | Multiple testing is undercorrected. | Every competitor has paired bootstrap and exact sign tests against BGE and locked two-hop; Holm-Bonferroni correction is reported per split. |
| 7 | Results overfit Hotpot val-500. | 2Wiki reverse transfer, 250/250 internal split, full 1000, and 5-fold OOF stability are reported live. |
| 8 | Linker noise invalidates bridge propagation. | Linker-noise ablation, title masking, missing-bridge and distractor strata are in `two_hop_diagnostics.json`. |
| 9 | Shared-pool scaling confounds first-stage precision. | Top-10/20/50/100 experiments report both performance and rank-1/rank-2 seed precision for dense and lexical pools. |
| 10 | 2Wiki cache is incomplete. | The remaining GPU-cache limitation is explicitly marked pending; 500-query offline dev evidence is complete and never presented as GPU cache coverage. |
| 11 | Cross-encoder and QA EM/F1 are missing. | Roadmap macros and pending status are retained; no unsupported numerical EM/F1 claims are added. |
| 12 | Complexity/latency may dominate. | Timing sidecars and deterministic propagation add only vectorized sparse ranking work, while PPR requires iterative normalized graph updates. |
