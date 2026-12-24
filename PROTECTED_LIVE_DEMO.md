# Protected live demo (v2.4)

The public dashboard continues to offer offline investigations and the saved live benchmark. Live inference requires a private access code, checked by the server on every live HTTP request. The code is separate from the Groq API key. The browser does not save the code or include it in exported reports. One live investigation is allowed at a time per application process. This is a demo guard, not production authentication or a distributed rate limiter.

## Update the existing project

Extract the ZIP into your existing project root (the folder with README.md and run_demo.py), replacing the six matching source/test files. It contains no API keys, results or generated datasets. Your existing README and results are preserved.

Run these commands in the project directory, using your activated Windows Python environment:

```powershell
python -m pip install -r requirements-llm.txt
python -m pytest -q
git add fraudlens/api.py web/index.html web/app.js web/style.css tests/test_dashboard_integration.py scripts/browser_live_smoke.py PROTECTED_LIVE_DEMO.md
git commit -m "Protect live LLM demo with private access code"
git push origin main
```

Wait for the new commit to deploy successfully while the existing live flag is still disabled.

## Render setup (existing service, native Python runtime)

In Render, change only the build command to:

```bash
pip install -r requirements-llm.txt && python -m fraudlens prepare --n 12000 --seed 42 && python -m fraudlens evaluate --n 80 --seed 42 && cp results/llm_metrics_paced.json artifacts/llm_metrics_paced.json
```

Keep your existing start command:

```bash
python -m uvicorn fraudlens.api:app --host 0.0.0.0 --port $PORT
```

Keep your existing PYTHON_VERSION, OMP_NUM_THREADS and OPENBLAS_NUM_THREADS values.

Generate a private demo access code locally:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

In Render's Environment settings, add/update the following values:
- GROQ_API_KEY: your existing Groq key, entered directly in Render.
- FRAUDLENS_LLM_MODEL: openai/gpt-oss-20b
- FRAUDLENS_DEMO_ACCESS_TOKEN: your newly generated private access code.
- FRAUDLENS_ENABLE_LLM_HTTP: 1 (only after the patched server is deployed).

Do not put either secret in GitHub, screenshots, logs, exported reports or this chat. Use Render's HTTPS URL. Save/redeploy with the new settings.

## Verify

1. Open /health on the deployed URL. Expect llm_enabled: true.
2. Open the dashboard, investigate T005000, then try the live button with an incorrect code; expect rejection without a provider call.
3. Enter your correct code and run the live investigation. Allow several minutes for provider pacing; first requests after inactivity may also have a cold start.
4. Confirm the live evidence report appears and export JSON. Report files must not contain your private code or Groq key.
5. Keep the demo code private. Disable live HTTP (set FRAUDLENS_ENABLE_LLM_HTTP=0 and redeploy) or rotate the code if it is disclosed.

Local CLI investigations do not require the demo access code. To use live HTTP locally, configure the same four environment variables in the shell before starting the server; do not store them in source control.

This patch was tested using simulated provider responses. Real live inference must be checked on Render with your own key and quota. The Render free plan may have resource limits, and Groq rate limits still apply. If a provider request fails, the offline report remains available.
