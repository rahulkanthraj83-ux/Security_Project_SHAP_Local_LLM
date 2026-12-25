# SHAP + Local LLM Update

Start with **LOCAL_LLM_SHAP_SETUP.md** for current Windows instructions, Ollama setup, verification status and explanation semantics. Python 3.11 or 3.12 is recommended.

# Updated original adaptive security project

This working copy is based on your uploaded app.py, fusion_demo.py, model modules and index.html. It preserves your original interface and Decision Tree + Isolation Forest design.

## Windows setup (Python 3.11 or 3.12 recommended)
Extract the complete folder. Open Command Prompt in it:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python app.py

Open http://127.0.0.1:5000/ . Model classification reports print during startup. Keep this window open.

Command Prompt 2, in the same project directory:

    python test_requests.py

The live test client uses only Python's standard library; no virtual-environment activation is needed in the second window. It records live_test_results.json and returns a nonzero exit code on failure.

Offline code regressions (with dependencies installed):

    python test_regressions.py

## Changes
- Signed browser-cookie tracker ID separates browser sessions on a shared IP. It is not authenticated identity or a complete NAT/abuse mitigation solution.
- Each preset resets that browser's history before the experiment; brute-force requests keep history within the experiment. Custom requests retain history until Reset Session History is clicked.
- Returned request descriptions redact password/passwd/pwd fields. Password inputs are visually masked.
- Browser report escapes request and reason strings to prevent reflected XSS through innerHTML.
- Feature extraction decodes URL encoding for up to five iterations.
- A clearly labelled COMMAND_INJECTION_RULE blocks shell separators followed by selected command names. This is a hybrid rule, NOT improved ML accuracy. Model probabilities and fused score remain unchanged by policy overrides.
- Report displays the triggered policy rule. High entropy is described as contextual evidence and is not shown as an attack reason for ALLOW.
- Debug reloader disabled. Invalid numeric simulation inputs return HTTP 400.

## Verified results in this environment
- Real uploaded CSIC files: training 4,830 records including 30 generic training-only examples; test 1,200 balanced CSIC records. Decision Tree accuracy after decoding change: 81.5%, not the historical 83.4%.
- Uploaded synthetic behavior CSV: train 600 normal sessions; test 250 (200 normal, 50 anomalous). Isolation Forest accuracy 96.0%; anomalous precision about 83%, recall 100%.
- 7 offline regression checks passed. These use sample models to isolate application behavior, not to measure accuracy.
- 12/12 live demonstration checks passed using models trained on the uploaded datasets. See live_test_output.txt and live_test_results.json. This is NOT a generalization or robustness benchmark. Scores vary with hour and session context.
- Browser automation was unavailable for this delivery. Escape logic and redaction were checked in code/API tests; capture fresh browser screenshots locally.

## Policy (unchanged original thresholds)
Weighted score = 0.6 * payload risk + 0.4 * behavior risk.
Either individual score >= 0.75 => BLOCK.
Otherwise fused score <0.3 ALLOW; <0.5 RATE_LIMIT; <0.75 STEP_UP_MFA; else BLOCK.
Impossible travel plus new device has a minimum STEP_UP_MFA response; five failed logins has minimum RATE_LIMIT. Command rule can block at a low model score, so always inspect the triggered rule.

## Limitations / pending work
This is a local academic demonstration, not a production WAF, authentication or MFA service. A 401 response signals simulated MFA; it does not complete a second-factor challenge. Credentials are synthetic. The report redaction does not make this a production credential-handling system; avoid credentials in URL query strings or screenshots.

Browser cookies can be cleared to reset state. Session reset and simulation controls are demo features. No durable audit store, account-level identity, trusted geolocation, distributed state, cleanup quotas, CSRF hardening or production serving configuration is supplied. Multiple tabs in one browser share a session. In-memory state is lost on restart.

Original training modules still have a sample-data fallback if datasets are removed; keep the included data files and inspect startup messages. Synthetic behavior evaluation is not evidence of real-world deployment effectiveness. Independent static-WAF benchmarking, comprehensive NAT calibration, final paper and final documentation remain pending. The original reasons are rule-based; the update also returns genuine SHAP tables and supports separately requested Ollama narration. Actual Ollama generation must be verified on your laptop.
