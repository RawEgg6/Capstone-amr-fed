### Louvain split (3 hospitals): test results, mean ± sd over 5 seeds

| Method | F1 (per-hospital cutoffs) | Worst-hospital F1 | AUROC |
|---|---|---|---|
| Local-only | 0.7085 ± 0.0050 | 0.7021 ± 0.0044 | 0.8308 ± 0.0038 |
| FedAvg | 0.7099 ± 0.0042 | 0.7052 ± 0.0029 | 0.8361 ± 0.0030 |
| Topo personalized (T=0.5) | 0.7119 ± 0.0041 | 0.7066 ± 0.0030 | 0.8372 ± 0.0030 |
| Uniform weights | 0.7094 ± 0.0030 | 0.7043 ± 0.0018 | 0.8348 ± 0.0027 |
| Topo | 0.7088 ± 0.0036 | 0.7036 ± 0.0024 | 0.8345 ± 0.0028 |
| FedProx | 0.7094 ± 0.0041 | 0.7045 ± 0.0028 | 0.8358 ± 0.0029 |
| FedMedian | 0.7095 ± 0.0038 | 0.7044 ± 0.0022 | 0.8349 ± 0.0037 |

### Organism split (10 hospitals): test results, mean ± sd over 5 seeds

| Method | F1 (per-hospital cutoffs) | Worst-hospital F1 | AUROC |
|---|---|---|---|
| Local-only | 0.7219 ± 0.0039 | 0.6959 ± 0.0058 | 0.8417 ± 0.0029 |
| FedAvg | 0.7257 ± 0.0027 | 0.7017 ± 0.0024 | 0.8470 ± 0.0024 |
| Topo personalized (T=0.25) | 0.7268 ± 0.0031 | 0.7027 ± 0.0036 | 0.8480 ± 0.0029 |
| Uniform weights | 0.7228 ± 0.0025 | 0.6988 ± 0.0020 | 0.8443 ± 0.0020 |
| Topo | 0.7239 ± 0.0028 | 0.6999 ± 0.0025 | 0.8449 ± 0.0030 |
| FedProx | 0.7246 ± 0.0029 | 0.7006 ± 0.0028 | 0.8466 ± 0.0025 |
| FedMedian | 0.7228 ± 0.0023 | 0.6986 ± 0.0020 | 0.8443 ± 0.0018 |

### Low data (10-hospital ward-mixture partition): mean test F1 over hospitals, mean ± sd over 5 seeds

| Data kept | Local-only | FedAvg | FedAvg − local-only (95% CI) | Seeds > 0 |
|---|---|---|---|---|
| 100% | 0.6996 ± 0.0018 | 0.6980 ± 0.0040 | -0.0016 [-0.0055, +0.0023] | 1/5 |
| 25% | 0.6895 ± 0.0065 | 0.6947 ± 0.0045 | +0.0052 [-0.0014, +0.0119] | 4/5 |
| 10% | 0.6762 ± 0.0059 | 0.6894 ± 0.0064 | +0.0132 [+0.0016, +0.0247] | 5/5 |
| 3% | 0.6569 ± 0.0062 | 0.6732 ± 0.0058 | +0.0162 [+0.0113, +0.0211] | 5/5 |

### New hospital (median-sized): test F1, mean ± sd over 5 seeds

| Labelled patients | Train from scratch | Federated model, no local training | Difference (95% CI) |
|---|---|---|---|
| 25 | 0.6097 ± 0.0172 | 0.6385 ± 0.0192 | +0.0288 [+0.0109, +0.0466] |
| 100 | 0.6622 ± 0.0153 | 0.6718 ± 0.0073 | +0.0095 [-0.0157, +0.0348] |
| 400 | 0.6861 ± 0.0138 | 0.6913 ± 0.0063 | +0.0052 [-0.0058, +0.0162] |
| all | 0.6994 ± 0.0052 | 0.6960 ± 0.0093 | -0.0034 [-0.0100, +0.0032] |

### New hospital (smallest): test F1, mean ± sd over 5 seeds

| Labelled patients | Train from scratch | Federated model, no local training | Difference (95% CI) |
|---|---|---|---|
| 25 | 0.6293 ± 0.0312 | 0.6518 ± 0.0294 | +0.0225 [+0.0087, +0.0363] |
| 100 | 0.6528 ± 0.0265 | 0.6762 ± 0.0083 | +0.0234 [-0.0136, +0.0605] |
| 400 | 0.6885 ± 0.0098 | 0.6953 ± 0.0084 | +0.0068 [-0.0019, +0.0155] |
| all | 0.6962 ± 0.0065 | 0.6944 ± 0.0100 | -0.0017 [-0.0072, +0.0037] |
