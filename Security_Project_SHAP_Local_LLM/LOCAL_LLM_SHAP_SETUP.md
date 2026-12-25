# Windows: SHAP + local Ollama setup

## 1. Install software
Use Python 3.11 or 3.12 (64-bit recommended for these package versions).
Install Ollama for Windows from https://ollama.com/download/windows . This is a separate local runtime, not a Python package. Open a new Command Prompt after installation.

Download the selected model once (internet required):

    ollama pull qwen2.5:1.5b

The model is approximately gigabyte-scale; check the download's reported size and allow several GB of free disk/RAM. It is NOT included in this project archive. After installation and model download, inference runs locally without a cloud API key. If the laptop is short on resources, performance may be slow. A small model can make errors: always verify its text against the report.

If Ollama is not running, open its application. Alternatively run `ollama serve` in a separate window. Do not start a second server if one already runs.

## 2. Project setup
Extract the archive to a NEW folder. Keep all Python modules, templates and data together. In Command Prompt 1, change to the extracted project directory:

    python -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python check_ollama.py
    python app.py

`check_ollama.py` performs a REAL local generation check on your laptop. Success returns `status: ok` and `source: local_ollama`. An unavailable message is not an LLM-generated explanation.

Open http://127.0.0.1:5000/ . Run a request. Below the existing Result Report you will see payload and behavioral SHAP tables. Click **Explain This Decision with Local LLM** for Ollama narration. Generation can take up to 90 seconds and the first request is often slower. Security verdicts are computed before LLM generation.

Command Prompt 2 in the same project directory:

    python test_requests.py

No third Python terminal is needed if the Ollama desktop background service is running. The live test script uses only the Python standard library.

## 3. Optional different local model
First pull the desired Ollama model, then in Command Prompt 1 before starting the app:

    set OLLAMA_MODEL=qwen2.5:1.5b
    python app.py

Replace the example with the exact installed model tag. The Python backend calls only http://127.0.0.1:11434; browser code calls relative project URLs, not localhost Ollama directly. Keep the Ollama service local rather than publicly exposing its API.

## 4. What the explanations actually mean
- Payload SHAP: Decision Tree class-1 probability attribution. Positive increases predicted malicious probability; negative reduces it. Base value plus all contributions reconstructs the model output.
- Behavior SHAP: Isolation Forest expected isolation-path-length attribution. Shorter paths indicate anomalies. Negative contributions shorten paths. These are NOT behavior-risk probability contributions. The displayed behavior risk is a transformed anomaly score, not a calibrated probability.
- The command-injection rule, minimum response floors and individual-model overrides are separate policy logic. SHAP explains model outputs, not these rules or the fused enforcement decision itself.
- The local LLM receives numeric scores, rule labels and model-feature evidence ONLY. Raw requests, passwords, usernames and session identifiers are not included in its prompt.
- The LLM narrates the evidence. It cannot modify the verdict, execute commands, or make authentication decisions. Treat generated claims as untrusted text; the UI escapes them using textContent.
- If SHAP fails, its status is unavailable; rule-based reasons remain available but are never labelled SHAP. If Ollama fails, the report explicitly labels it unavailable. There is no fabricated LLM fallback.

## 5. Testing status
Verified in this workspace: 7 regression checks, 5 explainability tests, and 12 live demonstration checks. Real TreeSHAP was exercised against BOTH models trained on the uploaded datasets. Payload reconstruction was checked numerically. Included JSON shows live SHAP evidence.

Ollama is not installed in this workspace, so REAL LLM inference and laptop performance have NOT been verified here. Its request/response adapter was tested with a stub transport, and the actual unavailable path was checked live. Run check_ollama.py locally to close this verification gap. No real LLM output screenshot is supplied or invented.

The 12 demonstration checks are not a comprehensive detection benchmark. SHAP does not improve classification accuracy: the current measured Decision Tree accuracy remains 81.5%; Isolation Forest accuracy remains 96.0% on the uploaded splits. Do not replace these with older slide numbers.

## 6. Remaining scope boundaries
This delivers SHAP integration and the local-LLM connector for the existing academic demo. It does not claim the entire capstone is finished: independent WAF benchmarking, robust account-level/NAT abuse handling, final IEEE paper, defense and production hardening still need separate work. MFA remains a simulated response, not a real authentication challenge.
