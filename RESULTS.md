# Multi-Agent Financial Fraud Investigation System — measured results

## Offline reference run (v2)
Numbers below are from the original development run; Windows reruns may differ slightly due to library/environment differences.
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

## Live experiment (Windows, v2.2, December 24, 2026)

Model requested: openai/gpt-oss-20b; seed 42; three held-out transactions; six investigations; 21-second minimum request spacing.

| Case | Single tokens | Multi tokens | Single elapsed (s) | Multi elapsed (s) |
|---|---:|---:|---:|---:|
| T011637 | 3407 | 4355 | 65.94 | 146.67 |
| T011578 | 3280 | 4478 | 83.67 | 146.92 |
| T010455 | 3188 | 4269 | 83.57 | 146.93 |
| Mean | 3291.67 | 4367.33 | 77.73 | 146.84 |

Both modes returned 3/3 successful grounded selections, 100% required tool and citation-ID coverage, zero unknown citations, zero fallbacks, and zero rate-limited investigations in the completed paced run. Total reported tokens: 22,977. Single-agent mode used 24.6% fewer tokens; multi-agent mode used 32.7% more relative to single-agent. No measured evidence-coverage gain from multi-agent in this sample. The elapsed times include pacing/retries, not isolated inference latency. These figures are transcribed from the user's completed terminal output; preserve the original checkpoint for the raw record.

The earlier unpaced evaluation recorded one successful run and five rate-limit errors. The paced comparison is a separate experiment; this is not a controlled rate limit or provider-quality study.

## Dashboard integration (v2.3)

T005000 exported from the live dashboard: score 0.063790894, threshold 0.252287683, 20 graph nodes, 27 links, two displayed device nodes (D0214, D0525). Three read-only tools, four valid stages, 10 claim IDs covering five evidence IDs, no missing/unknown citations, final finish reason stop, output mode model_selected, reported tokens 4237. See results/example_live_report.json for the original export.

32 automated tests passed in the v2.3 development environment; browser automation for v2.3 was blocked by missing Chromium. The Windows browser displayed the saved benchmark and successfully rendered and exported a real multi-agent investigation. Prior v2 Chromium smoke passed. Remote CI, Docker deployment and optional neural retrieval are unverified.

No independent factual-entailment labels, real fraud performance or broad statistical claim. Evidence identifiers and source-derived formatting constrain model output; they do not make underlying evidence independently correct. Three live cases are a pilot rather than a robust LLM quality benchmark.
