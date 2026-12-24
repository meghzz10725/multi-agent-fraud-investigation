# FraudLens AI v2
Evidence-first financial fraud investigation research prototype. Synthetic data, fictional policies and human review only. Not a PayPal product or a real payment authorization system.

## Run locally (Windows PowerShell, Python 3.12)
Extract the ZIP, open the fraudlens-ai folder in VS Code. The default has no paid APIs or model downloads.
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-llm.txt
$env:OMP_NUM_THREADS="1"
$env:OPENBLAS_NUM_THREADS="1"
.\.venv\Scripts\python.exe -m fraudlens prepare --n 12000 --seed 42
.\.venv\Scripts\python.exe -m fraudlens evaluate --n 80 --seed 42
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m uvicorn fraudlens.api:app --host 127.0.0.1 --port 8000
```
Alternatively, after dependency installation run ` .\.venv\Scripts\python.exe run_demo.py ` to generate missing artifacts, evaluate and launch in one command.

Open http://127.0.0.1:8000 for the dashboard and /docs for Swagger. Stop with Ctrl+C. On Linux/macOS substitute python3 for py -3.12 and .venv/bin/python for the Windows executable.
Generate/training writes artifacts; do not run it while serving the API. Never load external pickle/joblib files.

## Demo walkthrough
1. Search transaction T005000, click it; amount, threshold, risk score, graph, sensitivity and evidence notes are served by the Python API.
2. Change retrieval strategy and re-investigate. Graph mode connects evidence IDs -> concepts -> policy IDs with explicit paths. Local semantic uses LSA plus a domain concept index (not a pretrained neural embedding model). Hybrid combines lexical and semantic scores. Policy docs are illustrative, not official guidance.
3. Switch single/multi offline controller; both use the same three read-only tools. They are deterministic extractive controllers, not LLMs.
4. Export a report. View Experiments for actual generated model comparisons, retrieval, graph ablation and controller latency.
5. Optional live LLM modes add model-driven tool calling (single model vs three specialists + synthesizer) with bounded LangGraph tool loops. Narrative is unverified; IDs are checked against known evidence only, not factual entailment.

## Optional live LLM (Groq)
No key is included. Obtain a key and check account availability of a tool-capable model; never send credentials in chat or commit them.
```powershell
$env:GROQ_API_KEY="YOUR_KEY"
$env:FRAUDLENS_LLM_MODEL="YOUR_AVAILABLE_TOOL_CAPABLE_MODEL"
.\.venv\Scripts\python.exe -m fraudlens investigate T005000 --llm-model $env:FRAUDLENS_LLM_MODEL --multi-agent
.\.venv\Scripts\python.exe -m fraudlens evaluate-llm --llm-model $env:FRAUDLENS_LLM_MODEL --n 3
```
Live experiment explicitly incurs provider calls; measures failure, latency, tool/citation coverage and reported tokens. It is not a factuality benchmark. To expose LLM button on local dashboard, set $env:FRAUDLENS_ENABLE_LLM_HTTP="1" before restarting the local server. NEVER enable this unauthenticated paid endpoint on a public host. Keep the default disabled. Remove environment variables after use. Provider calls have not been run here; tested with injected fake model messages.

## Optional neural semantic retrieval
Install requirements-embeddings.txt separately. Obtain a trusted sentence-transformers embedding model locally (for example all-MiniLM-L6-v2); set FRAUDLENS_EMBEDDING_MODEL to its local folder before starting API. Default is reproducible no-download LSA/domain concepts. The optional transformer branch is implemented but not run here (download unavailable).

## Reproduce browser smoke
Install playwright and run python -m playwright install chromium. Start uvicorn on port 8765, then python scripts/browser_smoke.py. Set CHROMIUM_PATH to an alternative executable if appropriate. Tests require 6,000+ generated rows and evaluated benchmarks.

## Deploy / publish
Dockerfile builds the no-key dashboard and benchmark artifacts. Run docker build -t fraudlens-ai . then docker run --rm -p 127.0.0.1:8000:8000 fraudlens-ai. Docker build not verified here (Docker unavailable).
For GitHub, make a new repository under your own account, then git init, git add ., git commit -m "FraudLens AI v2", git branch -M main, git remote add origin YOUR_REPOSITORY_URL, git push -u origin main. CI is supplied but remote runs not verified. Deploy the Dockerfile on a host that supports Python containers; map the platform's port as required. Keep paid LLM API disabled on public demos; no auth/rate limiting for public paid inference. No remote GitHub or deployment was created.

## Results and caveats
The results/ directory contains an actual seeded run and example case; the dashboard reads freshly generated artifacts/ outputs. AP is average precision, not interpolated PR-AUC. Synthetic benchmark results should not be marketed as real fraud accuracy. Rule-defined policy targets and authored paraphrases are internal sanity tests, not blinded analyst labels. Both offline controllers intentionally share identical evidence; no claim multi-agent improves correctness. The enhanced forest improved precision versus same-data base forest but recall decreased. Graph policy coverage did not improve versus lexical or hybrid in the evaluated sample. See RESULTS.md for numbers and BLUEPRINT.md for design. No production usage, protected payment data, financial decisions, fine-tuning, or external model quality claims.
