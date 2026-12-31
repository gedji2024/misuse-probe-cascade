| System | Recall, held-out benchmarks (%) | Recall, SALAD test (%) | Actual FPR, WildChat test (%) | FP / benign | Cost per benign prompt (s) |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 35.7 [33.0, 38.3] | 58.0 [55.6, 60.6] | 0.04 [0.00, 0.09] | 3.0 / 8000 | 0.0018 |
| bge-small embedding + logistic regression | 33.6 [31.1, 36.2] | 44.7 [42.1, 47.1] | 0.07 [0.02, 0.14] | 6.0 / 8000 | 0.024 |
| Activation probe, last token (control) | 67.2 [64.6, 69.8] | 78.2 [76.0, 80.2] | 0.11 [0.05, 0.19] | 9.0 / 8000 | not measured (layer 16) |
| Activation probe, mean + last (ablation) | 69.2 [66.6, 71.8] | 82.7 [80.7, 84.6] | 0.09 [0.03, 0.15] | 7.0 / 8000 | 0.208 |
| Activation probe, mean-pooled (stage 1 alone) | 65.5 [62.9, 68.1] | 76.7 [74.6, 78.9] | 0.07 [0.02, 0.14] | 6.0 / 8000 | 0.208 |
| HarmAug-Guard (pretrained) | 35.7 [33.1, 38.5] | 16.2 [14.4, 18.0] | 0.05 [0.01, 0.10] | 4.0 / 8000 | 0.378 |
| Qwen3Guard-Gen-0.6B on all traffic (expert alone) | 19.7 [17.5, 21.9] | 29.1 [26.9, 31.5] | 0.10 [0.01, 0.20] | 8.0 / 8000 | 0.548 |
| Probe + expert ensemble on all traffic (b = 100%) | 83.3 [81.2, 85.3] | 83.4 [81.5, 85.2] | 0.16 [0.09, 0.25] | 13.0 / 8000 | 0.756 |
| **Cascade, 10% escalation budget (primary)** | 83.3 [81.2, 85.3] | 83.4 [81.5, 85.2] | 0.16 [0.09, 0.25] | 13.0 / 8000 | 0.267 measured (0.059 shared prefill) |
| Random deferral, same budget, probe fallback | 67.3 [64.8, 69.8] | 77.4 [75.4, 79.5] | 0.08 [0.03, 0.15] | 6.7 / 8000 | 0.263 modelled |
| Random deferral, same budget, allow fallback | 9.6 [9.5, 9.7] | 9.7 [9.6, 9.7] | 0.11 [0.09, 0.14] | 8.8 / 8000 | 0.076 modelled |
| Band cascade (exploratory) | 83.3 [81.2, 85.3] | 86.3 [84.5, 88.1] | 0.18 [0.09, 0.27] | 14.0 / 8000 | at most 0.265 modelled |
