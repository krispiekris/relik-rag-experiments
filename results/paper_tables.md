# Retrieval recall and pairwise significance

Recall is macro-averaged per query over gold titles. Confidence intervals are paired bootstrap percentile intervals (10,000 resamples; seed 42); p-values are exact two-sided sign tests excluding ties.

## Main recall table

| Dataset | Split | Method | R@2 | R@5 |
|---|---|---|---:|---:|
| hotpotqa | val_500 | BGE | 0.7410 | 0.9200 |
| hotpotqa | val_500 | One-hop ($\alpha=0.10$) | 0.7020 | 0.8980 |
| hotpotqa | val_500 | Two-hop combined ($\beta=0.150$) | 0.8270 | 0.9580 |
| hotpotqa | heldout_500 | BGE | 0.7560 | 0.9280 |
| hotpotqa | heldout_500 | One-hop ($\alpha=0.10$) | 0.7220 | 0.9140 |
| hotpotqa | heldout_500 | Two-hop combined ($\beta=0.150$) | 0.8230 | 0.9590 |
| hotpotqa | full_1000 | BGE | 0.7485 | 0.9240 |
| hotpotqa | full_1000 | One-hop ($\alpha=0.10$) | 0.7120 | 0.9060 |
| hotpotqa | full_1000 | Two-hop combined ($\beta=0.150$) | 0.8250 | 0.9585 |
| 2wiki | dev_500 | BGE | 0.7015 | 0.8895 |
| 2wiki | dev_500 | One-hop ($\alpha=0.10$) | 0.6910 | 0.8875 |
| 2wiki | dev_500 | Two-hop combined ($\beta=0.150$) | 0.8165 | 0.9665 |

## Pairwise significance table

Mean delta is the first method minus the second method. W/L/T counts are computed per query.

| Dataset | Split | Comparison | Metric | Mean delta | Paired bootstrap 95% CI | W/L/T | Exact sign-test p |
|---|---|---|---|---:|---:|---:|---:|
| hotpotqa | val_500 | one hop vs bge | recall@2 | -0.0390 | [-0.0560, -0.0220] | 16/52/432 | 1.407e-05 |
| hotpotqa | val_500 | one hop vs bge | recall@5 | -0.0220 | [-0.0340, -0.0100] | 9/31/460 | 0.0006795 |
| hotpotqa | val_500 | two hop combined vs bge | recall@2 | +0.0860 | [+0.0650, +0.1080] | 108/23/369 | 2.295e-14 |
| hotpotqa | val_500 | two hop combined vs bge | recall@5 | +0.0380 | [+0.0260, +0.0510] | 40/2/458 | 4.111e-10 |
| hotpotqa | val_500 | two hop combined vs one hop | recall@2 | +0.1250 | [+0.1020, +0.1490] | 140/20/340 | 2.292e-23 |
| hotpotqa | val_500 | two hop combined vs one hop | recall@5 | +0.0600 | [+0.0450, +0.0760] | 63/4/433 | 1.107e-14 |
| hotpotqa | heldout_500 | one hop vs bge | recall@2 | -0.0340 | [-0.0480, -0.0210] | 8/42/450 | 1.164e-06 |
| hotpotqa | heldout_500 | one hop vs bge | recall@5 | -0.0140 | [-0.0250, -0.0040] | 7/21/472 | 0.01254 |
| hotpotqa | heldout_500 | two hop combined vs bge | recall@2 | +0.0670 | [+0.0450, +0.0900] | 103/36/361 | 1.135e-08 |
| hotpotqa | heldout_500 | two hop combined vs bge | recall@5 | +0.0310 | [+0.0200, +0.0430] | 33/2/465 | 3.673e-08 |
| hotpotqa | heldout_500 | two hop combined vs one hop | recall@2 | +0.1010 | [+0.0770, +0.1260] | 132/33/335 | 3.165e-15 |
| hotpotqa | heldout_500 | two hop combined vs one hop | recall@5 | +0.0450 | [+0.0320, +0.0600] | 49/5/446 | 3.891e-10 |
| hotpotqa | full_1000 | one hop vs bge | recall@2 | -0.0365 | [-0.0475, -0.0260] | 24/94/882 | 5.56e-11 |
| hotpotqa | full_1000 | one hop vs bge | recall@5 | -0.0180 | [-0.0260, -0.0100] | 16/52/932 | 1.407e-05 |
| hotpotqa | full_1000 | two hop combined vs bge | recall@2 | +0.0765 | [+0.0610, +0.0920] | 211/59/730 | 3.133e-21 |
| hotpotqa | full_1000 | two hop combined vs bge | recall@5 | +0.0345 | [+0.0265, +0.0430] | 73/4/923 | 1.892e-17 |
| hotpotqa | full_1000 | two hop combined vs one hop | recall@2 | +0.1130 | [+0.0965, +0.1300] | 272/53/675 | 1.285e-36 |
| hotpotqa | full_1000 | two hop combined vs one hop | recall@5 | +0.0525 | [+0.0420, +0.0630] | 112/9/879 | 9.226e-24 |
| 2wiki | dev_500 | one hop vs bge | recall@2 | -0.0105 | [-0.0195, -0.0020] | 7/18/475 | 0.04329 |
| 2wiki | dev_500 | one hop vs bge | recall@5 | -0.0020 | [-0.0065, +0.0020] | 3/6/491 | 0.5078 |
| 2wiki | dev_500 | two hop combined vs bge | recall@2 | +0.1150 | [+0.0940, +0.1360] | 136/19/345 | 5.462e-23 |
| 2wiki | dev_500 | two hop combined vs bge | recall@5 | +0.0770 | [+0.0625, +0.0920] | 99/1/400 | 1.593e-28 |
| 2wiki | dev_500 | two hop combined vs one hop | recall@2 | +0.1255 | [+0.1050, +0.1465] | 141/14/345 | 1.405e-27 |
| 2wiki | dev_500 | two hop combined vs one hop | recall@5 | +0.0790 | [+0.0640, +0.0945] | 103/4/393 | 6.613e-26 |

**2Wiki cache note:** Cache coverage is incomplete: retrieval cache contains 500 queries and annotation cache contains 656 entries (0 retrieval queries lack annotations).
