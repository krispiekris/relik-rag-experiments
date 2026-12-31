# Stratification and Hybrid-Seed Results

## 2Wiki gold-count strata

Values are computed with the locked ranking implementations and parameters. Stratum-weighted R@2, R@5, and FS@2 are asserted against `full_journal_metrics.json` for all six methods (tolerance `1e-9`).

### 2-gold

| Method | R@2 | R@5 | FS@2 | FS@4 |
|---|---:|---:|---:|---:|
| first_stage | 0.7632 | 0.9223 | 0.5313 | 0.7694 |
| one_hop_title | 0.7794 | 0.9248 | 0.5589 | 0.7769 |
| rm3_lexical_prf | 0.7694 | 0.9248 | 0.5414 | 0.7769 |
| ppr_directed_hybrid | 0.7644 | 0.9411 | 0.5363 | 0.8471 |
| two_hop_combined | 0.9048 | 0.9799 | 0.8120 | 0.9373 |
| seed_weighted | 0.9098 | 0.9774 | 0.8221 | 0.9348 |

### >2-gold

| Method | R@2 | R@5 | FS@2 | FS@4 |
|---|---:|---:|---:|---:|
| first_stage | 0.4579 | 0.7599 | 0.0000 | 0.1782 |
| one_hop_title | 0.4851 | 0.7599 | 0.0000 | 0.1782 |
| rm3_lexical_prf | 0.4629 | 0.7673 | 0.0000 | 0.1485 |
| ppr_directed_hybrid | 0.4579 | 0.8267 | 0.0000 | 0.2574 |
| two_hop_combined | 0.4678 | 0.9134 | 0.0000 | 0.5644 |
| seed_weighted | 0.4728 | 0.8515 | 0.0000 | 0.3366 |

## Hybrid alpha identity and displacement

Hybrid reranking uses original raw BGE scores and locked `beta=0.15`; alpha=1.0 is asserted to match pure-BGE seeds and the locked two-hop ranking.

| Split | Alpha | W/L/T vs locked | Exact identity queries | Distractor-bridge displacement |
|---|---:|---:|---:|---:|
| HotpotQA val_500 | 0.5 | 10/44/446 | 0 | 19 |
| HotpotQA val_500 | 0.7 | 9/28/463 | 0 | 19 |
| HotpotQA val_500 | 0.85 | 6/16/478 | 0 | 21 |
| HotpotQA val_500 | 1.0 | 0/0/500 | 500 | 23 |
| HotpotQA heldout_500 | 0.5 | 14/44/442 | 0 | 31 |
| HotpotQA heldout_500 | 0.7 | 9/27/464 | 0 | 33 |
| HotpotQA heldout_500 | 0.85 | 5/18/477 | 0 | 34 |
| HotpotQA heldout_500 | 1.0 | 0/0/500 | 500 | 36 |

## Adaptive beta cross-pool evaluation

Each rule's `c` is selected on HotpotQA `val_500` by R@2. Scale statistics are computed over only the top-K candidate scores; every target is reported beside fixed `beta=0.15` and `beta=0.30` controls.

| Target | Method | Beta / c | R@2 | R@5 | FS@2 | FS@4 |
|---|---|---:|---:|---:|---:|---:|
| hotpotqa_heldout_500 | fixed_beta_0.15 | 0.15 | 0.8230 | 0.9590 | 0.6760 | 0.9060 |
| hotpotqa_heldout_500 | fixed_beta_0.30 | 0.30 | 0.8260 | 0.9630 | 0.6840 | 0.9120 |
| hotpotqa_heldout_500 | adaptive-std | c=3.0 | 0.8250 | 0.9630 | 0.6780 | 0.9120 |
| hotpotqa_heldout_500 | adaptive-range | c=0.75 | 0.8280 | 0.9620 | 0.6840 | 0.9060 |
| hotpotqa_heldout_500 | adaptive-iqr | c=4.0 | 0.8260 | 0.9610 | 0.6800 | 0.9080 |
| 2wiki_dev_500 | fixed_beta_0.15 | 0.15 | 0.8165 | 0.9665 | 0.6480 | 0.8620 |
| 2wiki_dev_500 | fixed_beta_0.30 | 0.30 | 0.8240 | 0.9715 | 0.6640 | 0.8820 |
| 2wiki_dev_500 | adaptive-std | c=3.0 | 0.8230 | 0.9715 | 0.6640 | 0.8820 |
| 2wiki_dev_500 | adaptive-range | c=0.75 | 0.8170 | 0.9705 | 0.6520 | 0.8820 |
| 2wiki_dev_500 | adaptive-iqr | c=4.0 | 0.8230 | 0.9715 | 0.6640 | 0.8820 |
| hotpotqa_shared_pool_K20 | fixed_beta_0.15 | 0.15 | 0.6055 | 0.7530 | 0.3210 | 0.5130 |
| hotpotqa_shared_pool_K20 | fixed_beta_0.30 | 0.30 | 0.6440 | 0.7835 | 0.3880 | 0.5740 |
| hotpotqa_shared_pool_K20 | adaptive-std | c=3.0 | 0.6940 | 0.8095 | 0.4770 | 0.6360 |
| hotpotqa_shared_pool_K20 | adaptive-range | c=0.75 | 0.6930 | 0.8090 | 0.4710 | 0.6350 |
| hotpotqa_shared_pool_K20 | adaptive-iqr | c=4.0 | 0.6910 | 0.8095 | 0.4730 | 0.6360 |
| hotpotqa_shared_pool_K100 | fixed_beta_0.15 | 0.15 | 0.6180 | 0.7615 | 0.3430 | 0.5380 |
| hotpotqa_shared_pool_K100 | fixed_beta_0.30 | 0.30 | 0.6625 | 0.8055 | 0.4180 | 0.6130 |
| hotpotqa_shared_pool_K100 | adaptive-std | c=3.0 | 0.6975 | 0.8320 | 0.4780 | 0.6740 |
| hotpotqa_shared_pool_K100 | adaptive-range | c=0.75 | 0.7065 | 0.8350 | 0.5060 | 0.6820 |
| hotpotqa_shared_pool_K100 | adaptive-iqr | c=4.0 | 0.6870 | 0.8190 | 0.4560 | 0.6490 |
| 2wiki_shared_pool_K20 | fixed_beta_0.15 | 0.15 | 0.5805 | 0.6890 | 0.2480 | 0.3600 |
| 2wiki_shared_pool_K20 | fixed_beta_0.30 | 0.30 | 0.6145 | 0.7065 | 0.3120 | 0.4040 |
| 2wiki_shared_pool_K20 | adaptive-std | c=3.0 | 0.6550 | 0.7215 | 0.3780 | 0.4440 |
| 2wiki_shared_pool_K20 | adaptive-range | c=0.75 | 0.6500 | 0.7195 | 0.3700 | 0.4420 |
| 2wiki_shared_pool_K20 | adaptive-iqr | c=4.0 | 0.6445 | 0.7215 | 0.3600 | 0.4420 |
| 2wiki_shared_pool_K100 | fixed_beta_0.15 | 0.15 | 0.5845 | 0.6975 | 0.2580 | 0.3800 |
| 2wiki_shared_pool_K100 | fixed_beta_0.30 | 0.30 | 0.6310 | 0.7325 | 0.3420 | 0.4460 |
| 2wiki_shared_pool_K100 | adaptive-std | c=3.0 | 0.6500 | 0.7495 | 0.3720 | 0.4860 |
| 2wiki_shared_pool_K100 | adaptive-range | c=0.75 | 0.6740 | 0.7535 | 0.4120 | 0.4960 |
| 2wiki_shared_pool_K100 | adaptive-iqr | c=4.0 | 0.6385 | 0.7470 | 0.3540 | 0.4740 |

### Validation c grid

#### std: selected c=3.0

| c | val R@2 | Delta vs fixed beta=0.15 |
|---:|---:|---:|
| 0.25 | 0.7710 | -0.0560 |
| 0.5 | 0.7890 | -0.0380 |
| 0.75 | 0.7990 | -0.0280 |
| 1.0 | 0.8150 | -0.0120 |
| 1.25 | 0.8120 | -0.0150 |
| 1.5 | 0.8130 | -0.0140 |
| 2.0 | 0.8180 | -0.0090 |
| 2.5 | 0.8180 | -0.0090 |
| 3.0 | 0.8200 | -0.0070 |
| 4.0 | 0.8180 | -0.0090 |

#### range: selected c=0.75

| c | val R@2 | Delta vs fixed beta=0.15 |
|---:|---:|---:|
| 0.25 | 0.8070 | -0.0200 |
| 0.5 | 0.8180 | -0.0090 |
| 0.75 | 0.8200 | -0.0070 |
| 1.0 | 0.8190 | -0.0080 |
| 1.25 | 0.8180 | -0.0090 |
| 1.5 | 0.8180 | -0.0090 |
| 2.0 | 0.8180 | -0.0090 |
| 2.5 | 0.8180 | -0.0090 |
| 3.0 | 0.8180 | -0.0090 |
| 4.0 | 0.8180 | -0.0090 |

#### iqr: selected c=4.0

| c | val R@2 | Delta vs fixed beta=0.15 |
|---:|---:|---:|
| 0.25 | 0.7700 | -0.0570 |
| 0.5 | 0.7870 | -0.0400 |
| 0.75 | 0.7970 | -0.0300 |
| 1.0 | 0.8030 | -0.0240 |
| 1.25 | 0.8070 | -0.0200 |
| 1.5 | 0.8120 | -0.0150 |
| 2.0 | 0.8160 | -0.0110 |
| 2.5 | 0.8200 | -0.0070 |
| 3.0 | 0.8200 | -0.0070 |
| 4.0 | 0.8210 | -0.0060 |

