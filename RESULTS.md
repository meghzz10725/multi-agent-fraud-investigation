# FraudLens AI v2 — measured results
Seed 42; 12,000 synthetic transactions; 7,200 train, 2,400 validation, 2,400 held-out test. Positive test prevalence 4.21%.

Model selected by validation AP: **forest_enhanced**.

| Model | AP | ROC-AUC | Precision | Recall | F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|
| logistic_base | 0.1331 | 0.7774 | 0.1373 | 0.6238 | 0.2250 | 0.0505 |
| forest_base | 0.1646 | 0.7936 | 0.1921 | 0.3861 | 0.2566 | 0.0404 |
| logistic_enhanced | 0.1715 | 0.7945 | 0.1623 | 0.4257 | 0.2350 | 0.0437 |
| forest_enhanced | 0.1703 | 0.7872 | 0.2632 | 0.1980 | 0.2260 | 0.0386 |
| boosted_enhanced | 0.1537 | 0.7719 | 0.2092 | 0.3168 | 0.2520 | 0.0386 |

Constant baseline AP: 0.0421.
Enhanced forest precision increased over base forest (26.3% vs 19.2%), but recall fell (19.8% vs 38.6%); AP increased slightly. Enhanced logistic has the best test AP, but selection is fixed by validation. Low precision and recall preclude production use.

| Retrieval method | Recall@2 | MRR@2 |
|---|---:|---:|
| lexical | 0.867 | 0.817 |
| semantic | 1.000 | 1.000 |
| hybrid | 1.000 | 1.000 |

30 authored queries, not a blinded evaluation. Semantic methods use LSA and concept vectors; terms overlap with author-defined domain vocabulary.

Graph, lexical and hybrid case-policy target coverage all 98.75% over 80 sampled cases. No graph retrieval quality gain demonstrated.
Schema validity and temporal graph consistency: 80/80. Median workflow latency 37.9 ms, p95 48.2 ms (local machine, may vary).

Offline sequential and parallel specialist variants both returned all available evidence IDs; 3 tools each. Median 5.6 ms vs 11.6 ms. This is not an LLM comparison.

Tests: automated backend 16 passing, browser smoke passing with Chromium. Live provider, optional neural embedding model, remote CI, and container deployment not verified. Browser test can be rerun using supplied script.

For live evaluation, run the opt-in CLI and independently rate each answer's support against original case evidence. Do not report ID checks as factual correctness.
