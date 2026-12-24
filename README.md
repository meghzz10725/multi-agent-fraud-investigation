# Multi-Agent Financial Fraud Investigation System

An end-to-end AI-powered research system for investigating
financial transactions using machine learning, knowledge graphs,
retrieval-augmented generation (RAG), and multi-agent AI.

The system combines transaction risk scoring, historical
relationship analysis, policy retrieval, and evidence-backed
LLM investigations to support human decision-making.

## Live Demo

- [Live Application](https://multi-agent-fraud-investigation.onrender.com/)
- [FastAPI Documentation](https://multi-agent-fraud-investigation.onrender.com/docs)

The public dashboard supports offline investigations and experiment
visualization without an API key. Live LLM investigations are
protected by a private access code.

Note: The application is hosted on Render's free tier.
The first request after inactivity may take a minute to load.

## Key Features

- ML-based fraud risk scoring across 12,000 synthetic transactions.
- Comparison of five machine learning model configurations.
- Temporal knowledge graphs connecting transactions, accounts,
  devices, and merchants.
- Lexical, semantic, hybrid, and graph-augmented policy retrieval.
- LangGraph-based single-agent and multi-agent investigations.
- LLM tool calling for risk, graph, and policy analysis.
- Evidence-grounded reports with citation validation.
- Source-derived factual rendering and deterministic fallback.
- Provider rate-limit handling, request pacing, and resumable
  experiments.
- Private access protection for live LLM inference.
- Interactive dashboard, experiment visualization, and JSON export.
- Automated testing and cloud deployment.

## System Architecture

```mermaid
flowchart TD
    A[Synthetic Transaction Data] --> B[SQLite and Temporal Features]

    B --> C[ML Risk Scoring]
    B --> D[Transaction Knowledge Graph]

    C --> E[Policy Retrieval]
    D --> E

    C --> F[Case Evidence]
    D --> F
    E --> F

    F --> G[Single-Agent Investigator]
    F --> H[Multi-Agent Investigator]
    F --> O[Offline Controller]

    H --> I[Risk Specialist]
    H --> J[Graph Specialist]
    H --> K[Policy Specialist]

    I --> L[Synthesis Agent]
    J --> L
    K --> L

    G --> M[Evidence Validation]
    L --> M

    M --> N[Source-Grounded Investigation Report]
    O --> N

    N --> P[FastAPI Dashboard and JSON Export]
```

Live LLM workflows use LangGraph orchestration and a Groq-hosted
GPT-OSS-20B model. Requests are deliberately paced to respect
provider quotas.

## Application Screenshots

### 1. Transaction Investigation Dashboard

Explore transactions, ML risk scores, historical account and
device relationships, and model sensitivity analysis.

![Investigation Dashboard](screenshots/s1.png)

### 2. Graph-Augmented Policy Retrieval

Retrieve relevant fictional policy documents and inspect
the evidence supporting an investigation report.

![Policy Retrieval](screenshots/s2.png)

### 3. Live Multi-Agent Investigation

Risk, graph, and policy specialists use dedicated tools to
inspect transaction evidence. A synthesis stage selects
validated claims for the final report.

![Multi-Agent Investigation](screenshots/s3.png)

### 4. Experiment Results

Compare ML models, retrieval strategies, temporal graph
consistency, and single-agent versus multi-agent performance.

![Evaluation Results](screenshots/s4.png)

## Experimental Results

All experiments use synthetic transaction data.

### Machine Learning Evaluation

The dataset contains 12,000 transactions generated with seed 42
and evaluated using chronological splits.

| Dataset Split | Percentage |
|---|---:|
| Training | 60% |
| Validation | 20% |
| Testing | 20% |

The final enhanced Random Forest configuration was selected
using validation average precision, with its classification
threshold tuned using validation F1.

| Metric | Held-Out Test Result |
|---|---:|
| ROC-AUC | 0.787 |
| Average Precision | 0.170 |
| Precision | 0.263 |
| Recall | 0.198 |
| F1 Score | 0.226 |

The model provides a risk signal for investigation rather than
a definitive fraud verdict.

### Retrieval Evaluation

Retrieval performance was evaluated using 30 curated
policy-related queries.

| Retrieval Method | Recall@2 |
|---|---:|
| Lexical | 86.7% |
| Semantic | 100% |
| Hybrid | 100% |

The default semantic retrieval method uses Latent Semantic
Analysis (LSA) and domain-specific concepts.

An optional neural embedding-based retrieval branch is
available but has not been experimentally evaluated.

### Knowledge Graph Evaluation

| Metric | Result |
|---|---:|
| Held-out cases evaluated | 80 |
| Temporal graph consistency | 100% |
| Case policy target coverage — lexical | 98.75% |
| Case policy target coverage — hybrid | 98.75% |
| Case policy target coverage — graph | 98.75% |

The transaction graph uses historical information available
as of the investigated event to avoid future-data leakage.

### Live LLM: Single-Agent vs Multi-Agent

Model: `openai/gpt-oss-20b`

Evaluation performed on three synthetic held-out cases.

| Metric | Single-Agent | Multi-Agent |
|---|---:|---:|
| Successful investigations | 3/3 | 3/3 |
| Validated evidence selections | 3/3 | 3/3 |
| Required tool coverage | 100% | 100% |
| Citation-ID coverage | 100% | 100% |
| Average token usage | 3,292 | 4,367 |
| Average elapsed time | 77.73 s | 146.84 s |
| Rate-limited attempts | 0 | 0 |

**Key finding:** The single-agent approach consumed approximately
24.6% fewer tokens while achieving the same measured tool and
citation-ID coverage in this small experiment.

Multi-agent orchestration provides separate specialist stages
and explicit investigation responsibilities, but it did not
demonstrate a measurable coverage improvement in this sample.

Elapsed times include intentional request pacing and are not
pure model inference latency.

The three-case benchmark demonstrates operational success,
not generalizable LLM accuracy or factual entailment.

See [RESULTS.md](RESULTS.md) for further experiment details.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, JavaScript |
| Machine Learning | scikit-learn, NumPy, Pandas |
| Agentic AI | LangGraph, LangChain |
| Large Language Model | Groq API, GPT-OSS-20B |
| Retrieval | TF-IDF, LSA, Hybrid RAG, Graph-Augmented Retrieval |
| Knowledge Graphs | NetworkX |
| Database | SQLite |
| Backend | FastAPI, Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Testing | pytest, Playwright smoke-test scripts |
| Deployment | Render, Docker configuration |
| Version Control | Git, GitHub |

## Local Installation

### 1. Clone the repository

```bash
git clone https://github.com/meghzz10725/multi-agent-fraud-investigation.git

cd multi-agent-fraud-investigation
```

### 2. Create a virtual environment

Python 3.12 or 3.13 is recommended.

Windows:

```powershell
py -3.13 -m venv .venv

.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python3 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements-llm.txt
```

### 4. Run the application

```bash
python run_demo.py
```

Open:

- Dashboard: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs

The offline investigation workflow does not require an API key.

## Optional Live LLM Investigation

Set your own Groq API key as a secure environment variable.

Windows PowerShell:

```powershell
$env:GROQ_API_KEY="YOUR_GROQ_API_KEY"
$env:FRAUDLENS_LLM_MODEL="openai/gpt-oss-20b"
```

For a command-line multi-agent investigation:

```powershell
python -m fraudlens investigate T005000 --llm-model $env:FRAUDLENS_LLM_MODEL --multi-agent
```

To enable live investigations through the local dashboard:

```powershell
$env:FRAUDLENS_ENABLE_LLM_HTTP="1"
$env:FRAUDLENS_DEMO_ACCESS_TOKEN=(python -c "import secrets; print(secrets.token_urlsafe(32))")
```

Keep the generated access code private. It is required by the
server to authorize live LLM requests.

Start the application from the same terminal:

```bash
python run_demo.py
```

Never commit API keys or private access codes to version control.

## Reproducing Experiments

Prepare the synthetic dataset and train the models:

```bash
python -m fraudlens prepare --n 12000 --seed 42
```

Run offline evaluation:

```bash
python -m fraudlens evaluate --n 80 --seed 42
```

Run the live LLM benchmark:

```powershell
python -m fraudlens evaluate-llm --llm-model $env:FRAUDLENS_LLM_MODEL --n 3
```

Live experiments require a configured provider account and
available quota. Request pacing means they may take several minutes.

Interrupted live benchmarks can be resumed using the same
configuration and the `--resume` option.

## Testing

```bash
python -m pytest -v
```

The development environment recorded **33 passing automated tests**,
including tests for:

- Synthetic dataset reproducibility.
- Temporal graph consistency and future-data exclusion.
- Retrieval functionality.
- Model feature leakage prevention.
- Tool calling and bounded execution.
- Evidence validation and citation normalization.
- Truncated or invalid LLM output handling.
- Provider rate-limit handling.
- FastAPI endpoints.
- Private access code validation.
- Concurrent live investigation protection.

Live LLM investigation was also manually verified on the
deployed Render application. Some provider tests use simulated
responses, and the latest automated browser checks could not
be completed because the development Chromium binary was missing.

## Deployment

The application is deployed using Render and FastAPI.

A Dockerfile is also included for containerized deployment
of the offline demonstration.

```bash
docker build -t multi-agent-fraud-investigation .

docker run --rm -p 127.0.0.1:8000:8000 multi-agent-fraud-investigation
```

The Docker deployment configuration is provided, but the
container build has not been independently verified.

Live inference uses server-side environment variables,
private access-code validation, request pacing, and
process-local concurrency protection.

## Repository Structure

```text
multi-agent-fraud-investigation/
│
├── fraudlens/       # ML, graph, retrieval, agents and API
├── policies/        # Fictional policies and evaluation queries
├── web/             # Analyst dashboard
├── tests/           # Automated tests
├── scripts/         # Browser smoke-test scripts
├── results/         # Reference experiment results
├── screenshots/     # Application screenshots
├── .github/         # CI configuration
├── Dockerfile
├── requirements.txt
├── requirements-llm.txt
├── requirements-embeddings.txt
├── run_demo.py
├── BLUEPRINT.md
├── RESULTS.md
└── README.md
```

## Limitations and Future Work

This project is an independent research prototype, not a
production fraud detection platform.

- Transactions, labels, and policy documents are synthetic.
- Model scores are not calibrated real-world fraud probabilities.
- Graph associations do not establish fraudulent activity.
- Citation-ID coverage does not independently establish factual
  correctness.
- The live LLM evaluation contains only three held-out cases.
- The private access code is demo protection rather than
  production-grade authentication.
- No payment is authorized, declined, or blocked by the system.

Future work could include evaluation on authorized real-world
datasets, independent analyst annotations, probability
calibration, neural retrieval benchmarks, production security,
and additional cloud deployment experiments.

## Author

**Meghana R**

B.E. Artificial Intelligence and Data Science

RNS Institute of Technology, Bengaluru

- [GitHub](https://github.com/meghzz10725)
- [LinkedIn](https://www.linkedin.com/in/meghana-r-79a701291/)

---

Independent AI/ML portfolio research project.
Not affiliated with PayPal or any other financial institution.