# Two-Hop Failure Diagnostics

## hotpotqa_val_500

### Structural Stratification
| Stratum | Count | Share | BGE R@2 | 1-hop R@2 | 2-hop R@2 | Delta R@2 |
|---|---:|---:|---:|---:|---:|---:|
| direct_gold_bridge | 446 | 89.20% | 0.7478 | 0.7063 | 0.8430 | +0.0953 |
| unlinked_gold_pair | 37 | 7.40% | 0.6081 | 0.6216 | 0.6081 | +0.0000 |
| query_title_parallel | 17 | 3.40% | 0.8529 | 0.7647 | 0.8824 | +0.0294 |

## hotpotqa_heldout_500

### Structural Stratification
| Stratum | Count | Share | BGE R@2 | 1-hop R@2 | 2-hop R@2 | Delta R@2 |
|---|---:|---:|---:|---:|---:|---:|
| direct_gold_bridge | 453 | 90.60% | 0.7583 | 0.7252 | 0.8389 | +0.0806 |
| unlinked_gold_pair | 28 | 5.60% | 0.6607 | 0.6429 | 0.5893 | -0.0714 |
| query_title_parallel | 19 | 3.80% | 0.8421 | 0.7632 | 0.7895 | -0.0526 |

## hotpotqa_full_1000

### Structural Stratification
| Stratum | Count | Share | BGE R@2 | 1-hop R@2 | 2-hop R@2 | Delta R@2 |
|---|---:|---:|---:|---:|---:|---:|
| direct_gold_bridge | 899 | 89.90% | 0.7531 | 0.7158 | 0.8409 | +0.0879 |
| unlinked_gold_pair | 65 | 6.50% | 0.6308 | 0.6308 | 0.6000 | -0.0308 |
| query_title_parallel | 36 | 3.60% | 0.8472 | 0.7639 | 0.8333 | -0.0139 |

## 2wiki_dev_500

### Structural Stratification
| Stratum | Count | Share | BGE R@2 | 1-hop R@2 | 2-hop R@2 | Delta R@2 |
|---|---:|---:|---:|---:|---:|---:|
| direct_gold_bridge | 454 | 90.80% | 0.6922 | 0.6828 | 0.8166 | +0.1244 |
| query_title_parallel | 31 | 6.20% | 0.7742 | 0.7419 | 0.8226 | +0.0484 |
| unlinked_gold_pair | 15 | 3.00% | 0.8333 | 0.8333 | 0.8000 | -0.0333 |

## Failure Taxonomies

| Split | Bucket | Count |
|---|---|---:|
| hotpotqa_full_1000 | distractor_bridge_displacement | 37 |
| hotpotqa_full_1000 | missing_gold_bridge_link | 22 |
| hotpotqa_full_1000 | **loss_count** | **59** |
| 2wiki_dev_500 | distractor_bridge_displacement | 15 |
| 2wiki_dev_500 | missing_gold_bridge_link | 4 |
| 2wiki_dev_500 | **loss_count** | **19** |

## Qualitative Case Studies

### hotpotqa_heldout_500
- **clean_2hop_win**: Who was the film which was Kim Dae-woo's directing debut about ?  
  - Gold: Forbidden Quest, Kim Dae-woo  
  - BGE top-2: Kim Dae-woo, Obsessed (2014 film)  
  - 2-hop top-2: Kim Dae-woo, Forbidden Quest  
  - Entity: forbidden quest | Bucket: two_hop_rescue  
- **rescued_1hop_loss**: The Duke Steps Out stars an actress who was ranked tenth on a list of greatest female Hollywood stars in what year?  
  - Gold: Joan Crawford, The Duke Steps Out  
  - BGE top-2: The Duke Steps Out, Joan Crawford  
  - 2-hop top-2: The Duke Steps Out, Joan Crawford  
  - Entity: None | Bucket: rescued_multi_entity_loss  
- **representative_2hop_failure**: The Company They Keep is a book written by Diana Pavlac Glyer, who is a professor at a university in Azusa, California, that was founded in 1899, and is under the auspices of what religion?  
  - Gold: Azusa Pacific University, The Company They Keep  
  - BGE top-2: The Company They Keep, Azusa Pacific University  
  - 2-hop top-2: Diana Pavlac Glyer, The Company They Keep  
  - Entity: diana pavlac glyer | Bucket: distractor_bridge_displacement  
### 2wiki_dev_500
- **clean_2hop_win**: Where was the director of film Silks And Satins born?  
  - Gold: J. Searle Dawley, Silks and Satins  
  - BGE top-2: Silks and Satins, Clarence Handyside  
  - 2-hop top-2: Silks and Satins, J. Searle Dawley  
  - Entity: j. searle dawley | Bucket: two_hop_rescue  
- **rescued_1hop_loss**: Are the bands The Lone Bellow and Xcrosscheckx, from the same country?  
  - Gold: The Lone Bellow, XCrosscheckx  
  - BGE top-2: The Lone Bellow, XCrosscheckx  
  - 2-hop top-2: The Lone Bellow, XCrosscheckx  
  - Entity: None | Bucket: rescued_multi_entity_loss  
- **representative_2hop_failure**: Which film whose director is younger, Dagudu Moothalu or Port Of Seven Seas?  
  - Gold: Adurthi Subba Rao, Dagudu Moothalu, James Whale, Port of Seven Seas  
  - BGE top-2: Port of Seven Seas, Dagudu Moothalu  
  - 2-hop top-2: Dagudu Moothalu, Avan Pithana?  
  - Entity: avan pithana? | Bucket: distractor_bridge_displacement  

