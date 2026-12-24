# Multi-Agent Financial Fraud Investigation System

**Evidence-first financial fraud investigation using machine learning, temporal knowledge graphs, retrieval and multi-agent AI.**

Multi-Agent Financial Fraud Investigation System is a research prototype that turns a synthetic transaction into a risk assessment, an inspectable transaction network, relevant fictional policy evidence and a human-review report. It compares single-agent and multi-agent investigation on the same case evidence. It is not a PayPal product, uses no real payment data, and does not authorize or block payments.

## Highlights

- Five candidate ML models with chronological train/validation/test splits and validation-only model/threshold selection.
- As-of transaction knowledge graph linking accounts, devices, merchants and transactions, with no future history.
- Lexical, local semantic (LSA + domain concepts), hybrid and graph-augmented policy retrieval.
- LangGraph single controller and multi-specialist workflows, with an optional Groq-hosted LLM selecting exact case-scoped evidence IDs.
- Source-derived factual rendering, strict claim validation, labelled deterministic fallback, bounded tool calls, request pacing, bounded retries and resumable experiments.
- FastAPI, a browser-based analyst console, JSON export, and saved ML/retrieval/LLM evaluation results.

## Architecture

```mermaid
flowchart TD
    T["Synthetic transaction stream"] --> D["SQLite + temporal features"]
    D --> R["ML risk scoring"]
    D --> G["As-of knowledge graph"]
    R --> P["Policy retrieval"]
    G --> P
    R --> E["Case-scoped evidence"]
    G --> E
    P --> E
    E --> O["Offline controller"]
    E --> S["Live single-agent"]
    E --> M["Live multi-specialist"]
    M --> A["Risk, graph, policy specialists"]
    A --> C["Synthesis selector"]
    S --> V["Validate claim IDs and tool access"]
    C --> V
    V --> N["Source-derived report / labelled fallback"]
    O --> H["Human-review recommendation"]
    N --> H
    H --> U["FastAPI dashboard + JSON export"]
```

Live provider requests are serialized and paced per process/model, even when LangGraph schedules independent specialists concurrently.

## Quick start (Windows, Python 3.12 or 3.13)

Python 3.13.7 was used for the recorded Windows live investigation.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-llm.txt
.\.venv\Scripts\python.exe run_demo.py
```

Open http://127.0.0.1:8000 (dashboard) or http://127.0.0.1:8000/docs (API). No API key is necessary for the offline demo. If Python 3.12 is installed instead, use `py -3.12`. On Linux/macOS, use `python3 -m venv .venv` and `.venv/bin/python`.

To reproduce the offline experiments explicitly (with the server stopped):

```powershell
.\.venv\Scripts\python.exe -m fraudlens prepare --n 12000 --seed 42
.\.venv\Scripts\python.exe -m fraudlens evaluate --n 80 --seed 42
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn fraudlens.api:app --host 127.0.0.1 --port 8000
```

Preparation regenerates the local model/data; it should not be run during an unfinished live benchmark. Never load an untrusted joblib/pickle.

## Demo walkthrough

1. Search for transaction **T005000** and run an investigation. Inspect the model score, review threshold, graph, sensitivity analysis and policy evidence.
2. Change retrieval strategy and compare the retrieved policies and explicit evidence paths.
3. Compare deterministic offline single/multi controllers, which share the same read-only tools.
4. Optionally run a configured live LLM investigation, inspect specialist statuses and the grounded report, and expand the raw audit.
5. Export the report as JSON. Explore model/retrieval comparisons and previously saved live benchmarks on the Experiments page.

See [example_live_report.json](results/example_live_report.json) for the verified dashboard export from T005000.

## Optional live LLM investigation

Install requirements-llm.txt. Set `GROQ_API_KEY` securely in your local environment and choose a tool-capable model available to your account. Never commit or publish keys. The recorded model was `openai/gpt-oss-20b`.

```powershell
$env:FRAUDLENS_LLM_MODEL="openai/gpt-oss-20b"
.\.venv\Scripts\python.exe -m fraudlens investigate T005000 --llm-model $env:FRAUDLENS_LLM_MODEL --multi-agent
.\.venv\Scripts\python.exe -m fraudlens evaluate-llm --llm-model $env:FRAUDLENS_LLM_MODEL --n 3
```

The live benchmark makes paid or quota-limited provider calls. The 21-second pacing means a three-case benchmark can take around 11 minutes. Checkpoint: `artifacts/llm_metrics_paced.json`. If stopped by a quota limit, wait for the relevant reset and resume with identical settings:

```powershell
.\.venv\Scripts\python.exe -m fraudlens evaluate-llm --llm-model $env:FRAUDLENS_LLM_MODEL --n 3 --resume
```

Completed investigations are not repeated; a partially completed investigation may repeat some calls. Checkpoint validation requires unchanged case IDs, model, inputs, and selected source code. To enable live HTTP locally, set `$env:FRAUDLENS_ENABLE_LLM_HTTP="1"` before launching uvicorn on 127.0.0.1. Keep the unauthenticated live endpoint disabled on any public deployment.

## Evaluation summary

| Experiment | Measured result |
|---|---|
| Synthetic dataset | 12,000 transactions; chronological 60/20/20 |
| Selected enhanced random forest | AP 0.1703; ROC-AUC 0.7872; precision 0.2632; recall 0.1980 (reference run) |
| Retrieval sanity benchmark | Recall@2: lexical 86.7%; semantic/hybrid 100% across 30 curated queries |
| Temporal graph consistency | 80/80 sampled held-out cases |
| Live single-agent and multi-agent | 3/3 valid grounded selections each; 100% required tool and citation-ID coverage |
| Live token usage | 3,292 vs 4,367 mean tokens; single-agent consumed 24.6% fewer tokens in this sample |
| Automated tests | 32 passed in development environment (including simulated provider tests) |

The live comparison covers only three synthetic held-out cases. It demonstrates operational evidence-selection success, not 100% fraud accuracy or independently verified factual entailment. Multi-agent mode returned no measured coverage improvement and consumed more tokens. Elapsed times include deliberate pacing. See [RESULTS.md](RESULTS.md) and [BLUEPRINT.md](BLUEPRINT.md).

## Repository layout

```text
fraudlens/     Data, ML, graph/retrieval, workflows, agents, provider, API, evaluation
policies/      Fictional policy documents and curated evaluation queries
web/           Analyst dashboard
tests/         Automated tests, including simulated provider behavior
scripts/       Optional Playwright smoke tests
results/       Reference experiment artifacts and verified synthetic live export
artifacts/     Generated local files (excluded from version control)
.github/       CI configuration
Dockerfile    Offline demo container definition
```

## Browser checks and optional neural retrieval

Install Playwright and Chromium separately, start uvicorn on port 8765 and run `python scripts/browser_smoke.py` and `python scripts/browser_live_smoke.py`. The latter uses mocked provider responses and no quota. Updated v2.3 browser automation was blocked by a missing development Chromium binary; the actual Windows browser investigation, benchmark display and export were verified manually.

An optional sentence-transformers branch can use a trusted local embedding model via `FRAUDLENS_EMBEDDING_MODEL` after installing requirements-embeddings.txt. This branch was not evaluated. The default reproducible semantic retrieval uses LSA/domain concepts, not a pretrained neural encoder.

## Deployment and limitations

The Dockerfile defines an offline demo image. Build/run instructions:
```bash
docker build -t multi-agent-fraud-investigation .
docker run --rm -p 127.0.0.1:8000:8000 multi-agent-fraud-investigation
```
Docker build and remote CI are not yet verified. Do not enable unauthenticated live inference publicly. Saved live metrics must be copied into the deployment artifacts directory if displaying them in a public demo; the default image provides offline reports.

The data, policy content and labels are synthetic. Graph association is not proof of fraud. Risk sensitivity is not causal, and model scores are not calibrated real-world fraud probabilities. Graph-augmented retrieval did not outperform lexical/hybrid case-policy coverage on the internal sample. Production adoption would require independent analyst labels, representative authorized data, calibration, fairness/privacy review, monitoring, authentication and stronger security controls.

**Author:** Meghana R. — independent portfolio research project.
