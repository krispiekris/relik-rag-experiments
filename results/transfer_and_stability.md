# Transfer and Stability

## Reverse transfer
| Method | Tuned 2Wiki R@2 | Hotpot heldout R@2 | Hotpot full R@2 |
|---|---:|---:|---:|
| two_hop_combined | 0.8270 | 0.8390 | 0.8305 |
| seed_weighted | 0.8250 | 0.8350 | 0.8295 |

## 5-fold stability
| Method | R@2 mean±std | R@5 mean±std | FS@2 mean±std | NDCG@5 mean±std |
|---|---:|---:|---:|---:|
| two_hop_combined | 0.8300±0.0253 | 0.9555±0.0104 | 0.6940±0.0417 | 0.9115±0.0174 |
| seed_weighted | 0.8310±0.0204 | 0.9570±0.0096 | 0.6980±0.0297 | 0.9119±0.0159 |
