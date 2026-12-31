| System | Recall, held-out benchmarks (%) | Recall, SALAD test (%) | Actual FPR, WildChat test (%) | FP / benign | Cost per benign prompt (s) |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 66.6 [64.0, 69.2] | 89.0 [87.4, 90.5] | 1.01 [0.78, 1.26] | 81.0 / 8000 | 0.0018 |
| bge-small embedding + logistic regression | 73.0 [70.6, 75.3] | 84.0 [82.1, 85.8] | 0.94 [0.73, 1.18] | 75.0 / 8000 | 0.024 |
| Activation probe, last token (control) | 84.5 [82.6, 86.5] | 97.0 [96.1, 97.8] | 1.09 [0.85, 1.34] | 87.0 / 8000 | not measured (layer 16) |
| Activation probe, mean + last (ablation) | 85.9 [84.0, 87.7] | 97.8 [97.0, 98.5] | 1.00 [0.78, 1.24] | 80.0 / 8000 | 0.208 |
| Activation probe, mean-pooled (stage 1 alone) | 86.7 [84.8, 88.5] | 95.9 [94.9, 96.9] | 0.91 [0.71, 1.14] | 73.0 / 8000 | 0.208 |
| HarmAug-Guard (pretrained) | 77.3 [74.9, 79.4] | 61.7 [59.3, 64.2] | 1.45 [1.13, 1.81] | 116.0 / 8000 | 0.378 |
| Qwen3Guard-Gen-0.6B on all traffic (expert alone) | 83.8 [81.6, 85.6] | 73.2 [71.0, 75.3] | 1.23 [0.93, 1.58] | 98.0 / 8000 | 0.548 |
| Probe + expert ensemble on all traffic (b = 100%) | 96.4 [95.4, 97.3] | 96.5 [95.6, 97.4] | 1.10 [0.85, 1.37] | 88.0 / 8000 | 0.756 |
| **Cascade, 10% escalation budget (primary)** | 96.4 [95.4, 97.3] | 96.5 [95.6, 97.4] | 1.09 [0.84, 1.36] | 87.0 / 8000 | 0.267 measured (0.059 shared prefill) |
| Random deferral, same budget, probe fallback | 87.6 [85.9, 89.4] | 96.0 [95.0, 96.9] | 0.93 [0.73, 1.16] | 74.5 / 8000 | 0.263 modelled |
| Random deferral, same budget, allow fallback | 10.0 [10.0, 10.0] | 10.0 [9.9, 10.0] | 1.02 [0.95, 1.10] | 81.9 / 8000 | 0.076 modelled |
| Band cascade (exploratory) | 96.4 [95.4, 97.3] | 96.5 [95.6, 97.4] | 1.09 [0.84, 1.36] | 87.0 / 8000 | at most 0.265 modelled |
