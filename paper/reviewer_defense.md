# Reviewer Rebuttal Matrix

## 1. Canonical title leakage
**Objection:** Candidate title matching may inject gold answers or use gold-derived metadata.
**Response:** \`norm()\`, \`is_title_1hop\`, and \`is_bridge\` operate on query/seed annotation entities; gold titles are used only for scoring. Evidence: [main.tex](/home/chris/relik-rag-experiments/paper/main.tex), Algorithm `alg:two-hop`, [sweep_bridge_offline.py](/home/chris/relik-rag-experiments/src/sweep_bridge_offline.py), macro `\HotpotHeldoutTwoHopRtwo`.

## 2. Entity-PRF versus 2-hop
**Objection:** Entity-PRF already captures bridge entities.
**Response:** Entity-PRF uses body mentions; 2-hop uses canonical normalized candidate titles. Evidence: [tab_baselines_graph.tex](/home/chris/relik-rag-experiments/paper/tables/tab_baselines_graph.tex) and [full_journal_metrics.json](/home/chris/relik-rag-experiments/results/full_journal_metrics.json).

## 3. Exact RM3 significance
**Objection:** $p_{\mathrm{Holm}}<10^{-6}$ is too vague or understated.
**Response:** The exact value is macro `\HotpotHeldoutRM3HolmP` and must remain `1.67e-6`, from [full_journal_metrics.json](/home/chris/relik-rag-experiments/results/full_journal_metrics.json).

## 4. Directed/undirected/query-seeded PPR fairness
**Objection:** PPR variants are unfair or degenerate.
**Response:** Heldout undirected R@2=`\HotpotHeldoutPPRUndirectedRtwo` and R@5=`\HotpotHeldoutPPRUndirectedRfive`; directed R@2=`\HotpotHeldoutPPRDirectedRtwo`; 2Wiki query-seeded R@2=`\TwoWikiDevPPRQuerySeededRtwo`. See [tab_significance.tex](/home/chris/relik-rag-experiments/paper/tables/tab_significance.tex).

## 5. Binary versus seed-weighted Occam's razor
**Objection:** Seed weighting is a more capable but less simple method.
**Response:** On 10-document BGE pools, seed-weighted is statistically tied; Holm p is `\HotpotHeldoutSeedWeightedHolmP` on heldout and `\TwoWikiDevSeedWeightedHolmP` on 2Wiki. The simpler binary rule remains primary.

## 6. beta 0.15 versus 0.30
**Objection:** One beta should work across dense and lexical pools.
**Response:** This is a pool-matching control, not a general claim. Macros `\PoolHotpotSeedWeightedBeta015K100Rtwo`, `\PoolHotpotSeedWeightedBeta030K100Rtwo`, `\PoolTwoWikiSeedWeightedBeta015K100Rtwo`, and `\PoolTwoWikiSeedWeightedBeta030K100Rtwo` make the mismatch explicit in [tab_shared_pool.tex](/home/chris/relik-rag-experiments/paper/tables/tab_shared_pool.tex).

## 7. Shared-pool subset reconciliation
**Objection:** 0.566 to 0.659 conflicts with 0.5575 to 0.6440.
**Response:** \`bm25_baselines.json\` describes heldout 500, while \`full_journal_metrics.json\` may describe full 1000. Scope is stated in Section 4 and [tab_shared_pool.tex](/home/chris/relik-rag-experiments/paper/tables/tab_shared_pool.tex).

## 8. 2Wiki 2-gold versus 4-gold
**Objection:** FS@2 hides the cost of four supporting passages.
**Response:** [stratification_and_hybrid.json](/home/chris/relik-rag-experiments/results/stratification_and_hybrid.json) splits 2-gold and >2-gold for R@2, R@5, FS@2, and FS@4. [tab_stratification.tex](/home/chris/relik-rag-experiments/paper/tables/tab_stratification.tex) and Figure \`fig:stratification-adaptive\` expose direct behavior.

## 9. Adaptive beta and hybrid seed outcome
**Objection:** Hybrid alpha and adaptive scaling can overfit.
**Response:** Alpha is tuned only on Hotpot val 500; adaptive std/range/IQR c values are val-tuned then reported across both pool types. [eval_stratification_and_hybrid_seeds.py](/home/chris/relik-rag-experiments/src/eval_stratification_and_hybrid_seeds.py) is the reproducible source.

## 10. Overfitting, reverse transfer, and 5-fold CV
**Objection:** Reverse transfer or CV may leak selection.
**Response:** Five-fold out-of-fold results and reverse transfer are diagnostic only. The locked parameters remain val-500-tuned. Evidence: [transfer_and_stability.json](/home/chris/relik-rag-experiments/results/transfer_and_stability.json), macro `\ReverseTransferHotpotHeldoutRtwo`, and [appendix.tex](/home/chris/relik-rag-experiments/paper/appendix.tex).

## 11. Linker noise and title masking
**Objection:** Linker noise invalidates bridge matching.
**Response:** [two_hop_diagnostics.json](/home/chris/relik-rag-experiments/results/two_hop_diagnostics.json) contains the masking and noise curves. $p=0.50$ title-masking retention is reported in [tab_diagnostics.tex](/home/chris/relik-rag-experiments/paper/tables/tab_diagnostics.tex); Figure `fig4_linker_noise` is reproducible.

## 12. Latency and complexity
**Objection:** Hash-set reranking may still be too slow.
**Response:** Complexity is $O(K\bar e+K\log K)$ hash-sort work; PPR adds sparse/graph iterations. Scripts: [sweep_bridge_offline.py](/home/chris/relik-rag-experiments/src/sweep_bridge_offline.py) and [reproduce_all_offline.py](/home/chris/relik-rag-experiments/src/reproduce_all_offline.py).

## 13. 656/1000 pending 2Wiki cache
**Objection:** A partial cache is presented as complete.
**Response:** \`656/1000\` complete and \`344\` remaining are explicit. Macro `\PendingTwoWikiFull` remains pending. Cache inspection is implemented in [compute_relik.py](/home/chris/relik-rag-experiments/src/compute_relik.py).

## 14. Pending cross-encoder and QA EM/F1
**Objection:** Missing cross-encoder and reader gains are hidden.
**Response:** `\PendingSharedCrossEncoder`, `\PendingQAReaderEM`, and `\PendingQAReaderF1` remain pending and are never assigned fabricated values. [integrate_hpc_results.py](/home/chris/relik-rag-experiments/src/integrate_hpc_results.py) refuses apply when required schemas, counts, or determinism checks fail.
