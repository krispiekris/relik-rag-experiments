# Graph and Weighted Baselines

### Per-question 10-doc pools
| Method | Split | R@2 | R@5 | Delta vs BGE R@2 | W/L/T R@2 |
|---|---|---:|---:|---:|---:|
| bge | hotpotqa_val_500 | 0.7410 | 0.9200 | +0.0000 | 0/0/500 |
| one_hop_body | hotpotqa_val_500 | 0.7020 | 0.8980 | -0.0390 | 16/52/432 |
| one_hop_title | hotpotqa_val_500 | 0.7490 | 0.9200 | +0.0080 | 14/7/479 |
| two_hop_combined | hotpotqa_val_500 | 0.8270 | 0.9580 | +0.0860 | 108/23/369 |
| ppr_query_seeded | hotpotqa_val_500 | 0.6190 | 0.8330 | -0.1220 | 61/162/277 |
| ppr_undirected_hybrid | hotpotqa_val_500 | 0.7460 | 0.9310 | +0.0050 | 22/17/461 |
| ppr_directed_hybrid | hotpotqa_val_500 | 0.7480 | 0.9470 | +0.0070 | 9/2/489 |
| idf_weighted | hotpotqa_val_500 | 0.8260 | 0.9580 | +0.0850 | 107/23/370 |
| seed_weighted | hotpotqa_val_500 | 0.8280 | 0.9520 | +0.0870 | 104/18/378 |
| margin_gated_two_hop | hotpotqa_val_500 | 0.8270 | 0.9580 | +0.0860 | 108/23/369 |
| bidirectional_or_corroborated_bridge | hotpotqa_val_500 | 0.8120 | 0.9580 | +0.0710 | 109/36/355 |
| degree_capped_bridge | hotpotqa_val_500 | 0.8270 | 0.9580 | +0.0860 | 108/23/369 |
| three_hop | hotpotqa_val_500 | 0.8270 | 0.9570 | +0.0860 | 108/23/369 |
| calibrated | hotpotqa_val_500 | 0.8140 | 0.9480 | +0.0730 | 88/16/396 |
| bge | hotpotqa_heldout_500 | 0.7560 | 0.9280 | +0.0000 | 0/0/500 |
| one_hop_body | hotpotqa_heldout_500 | 0.7220 | 0.9140 | -0.0340 | 8/42/450 |
| one_hop_title | hotpotqa_heldout_500 | 0.7610 | 0.9270 | +0.0050 | 12/7/481 |
| two_hop_combined | hotpotqa_heldout_500 | 0.8230 | 0.9590 | +0.0670 | 103/36/361 |
| ppr_query_seeded | hotpotqa_heldout_500 | 0.6560 | 0.8620 | -0.1000 | 58/139/303 |
| ppr_undirected_hybrid | hotpotqa_heldout_500 | 0.7470 | 0.9400 | -0.0090 | 15/24/461 |
| ppr_directed_hybrid | hotpotqa_heldout_500 | 0.7620 | 0.9500 | +0.0060 | 10/4/486 |
| idf_weighted | hotpotqa_heldout_500 | 0.8230 | 0.9590 | +0.0670 | 103/36/361 |
| seed_weighted | hotpotqa_heldout_500 | 0.8320 | 0.9580 | +0.0760 | 106/30/364 |
| margin_gated_two_hop | hotpotqa_heldout_500 | 0.8260 | 0.9590 | +0.0700 | 105/35/360 |
| bidirectional_or_corroborated_bridge | hotpotqa_heldout_500 | 0.8090 | 0.9600 | +0.0530 | 104/48/348 |
| degree_capped_bridge | hotpotqa_heldout_500 | 0.8220 | 0.9590 | +0.0660 | 102/36/362 |
| three_hop | hotpotqa_heldout_500 | 0.8220 | 0.9600 | +0.0660 | 102/37/361 |
| calibrated | hotpotqa_heldout_500 | 0.8140 | 0.9530 | +0.0580 | 82/24/394 |
| bge | hotpotqa_full_1000 | 0.7485 | 0.9240 | +0.0000 | 0/0/1000 |
| one_hop_body | hotpotqa_full_1000 | 0.7120 | 0.9060 | -0.0365 | 24/94/882 |
| one_hop_title | hotpotqa_full_1000 | 0.7550 | 0.9235 | +0.0065 | 26/14/960 |
| two_hop_combined | hotpotqa_full_1000 | 0.8250 | 0.9585 | +0.0765 | 211/59/730 |
| ppr_query_seeded | hotpotqa_full_1000 | 0.6375 | 0.8475 | -0.1110 | 119/301/580 |
| ppr_undirected_hybrid | hotpotqa_full_1000 | 0.7465 | 0.9355 | -0.0020 | 37/41/922 |
| ppr_directed_hybrid | hotpotqa_full_1000 | 0.7550 | 0.9485 | +0.0065 | 19/6/975 |
| idf_weighted | hotpotqa_full_1000 | 0.8245 | 0.9590 | +0.0760 | 210/59/731 |
| seed_weighted | hotpotqa_full_1000 | 0.8300 | 0.9550 | +0.0815 | 210/48/742 |
| margin_gated_two_hop | hotpotqa_full_1000 | 0.8265 | 0.9585 | +0.0780 | 213/58/729 |
| bidirectional_or_corroborated_bridge | hotpotqa_full_1000 | 0.8105 | 0.9590 | +0.0620 | 213/84/703 |
| degree_capped_bridge | hotpotqa_full_1000 | 0.8245 | 0.9585 | +0.0760 | 210/59/731 |
| three_hop | hotpotqa_full_1000 | 0.8245 | 0.9585 | +0.0760 | 210/60/730 |
| calibrated | hotpotqa_full_1000 | 0.8140 | 0.9505 | +0.0655 | 170/40/790 |
| bge | 2wiki_dev_500 | 0.7015 | 0.8895 | +0.0000 | 0/0/500 |
| one_hop_body | 2wiki_dev_500 | 0.6910 | 0.8875 | -0.0105 | 7/18/475 |
| one_hop_title | 2wiki_dev_500 | 0.7200 | 0.8915 | +0.0185 | 24/0/476 |
| two_hop_combined | 2wiki_dev_500 | 0.8165 | 0.9665 | +0.1150 | 136/19/345 |
| ppr_query_seeded | 2wiki_dev_500 | 0.7265 | 0.9245 | +0.0250 | 72/46/382 |
| ppr_undirected_hybrid | 2wiki_dev_500 | 0.7150 | 0.9175 | +0.0135 | 24/10/466 |
| ppr_directed_hybrid | 2wiki_dev_500 | 0.7025 | 0.9180 | +0.0010 | 2/1/497 |
| idf_weighted | 2wiki_dev_500 | 0.8165 | 0.9665 | +0.1150 | 136/19/345 |
| seed_weighted | 2wiki_dev_500 | 0.8215 | 0.9520 | +0.1200 | 138/15/347 |
| margin_gated_two_hop | 2wiki_dev_500 | 0.8185 | 0.9650 | +0.1170 | 138/19/343 |
| bidirectional_or_corroborated_bridge | 2wiki_dev_500 | 0.8000 | 0.9665 | +0.0985 | 129/28/343 |
| degree_capped_bridge | 2wiki_dev_500 | 0.8165 | 0.9665 | +0.1150 | 136/19/345 |
| three_hop | 2wiki_dev_500 | 0.8155 | 0.9665 | +0.1140 | 136/20/344 |
| calibrated | 2wiki_dev_500 | 0.7945 | 0.9460 | +0.0930 | 110/14/376 |

## Locked Hyperparameters

| Parameter | Value |
|---|---:|
| ppr_undirected_d | 0.7 |
| ppr_undirected_gamma | 0.05 |
| ppr_directed_d | 0.85 |
| ppr_directed_gamma | 0.3 |
| ppr_undirected_val_r2 | 0.746 |
| ppr_directed_val_r2 | 0.748 |
| idf_beta | 0.15 |
| seed_beta | 0.15 |
| w2 | 0.15 |
| beta2 | 0.15 |
| beta3 | 0.05 |
| constrained | False |
| calibration_mode | minmax |
| calibration_beta | 0.3 |
| bm25_beta | 0.3 |

