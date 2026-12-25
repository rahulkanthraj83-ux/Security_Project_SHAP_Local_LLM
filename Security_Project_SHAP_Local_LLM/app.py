"""
LOCAL DEMO WEB APP -- protected by your fusion security middleware
=====================================================================
This is a tiny Flask website with 2 endpoints:
  - /login   (simulates a login form)
  - /search  (simulates a search box, e.g. an e-commerce search)

Every request to these endpoints passes through your fusion pipeline
(Layer 1 payload check + Layer 2 behavior check + fusion + response)
BEFORE the "real" endpoint logic runs. This mirrors how a real WAF
sits in front of a web app.

HOW TO RUN THIS:
1. In one terminal:  python3 app.py
   (starts the website on http://127.0.0.1:5000)
2. In another terminal: python3 test_requests.py
   (fires a set of normal + attack requests at the running app)

You can also just open http://127.0.0.1:5000/search?q=hello in a
browser to try a single request manually.
"""

from flask import Flask, request, jsonify, render_template
from fusion_demo import evaluate_request
from layer1_payload_classifier import train_payload_model_from_csic
from layer2_behavior_detector import train_behavior_model_from_dataset
import time
import secrets
from flask import session
from pathlib import Path
import os

os.chdir(Path(__file__).resolve().parent)
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax")

# Train both models ONCE when the server starts (not on every request --
# that would be slow and pointless, since the training data doesn't change).
# Uses the properly-trained models (real CSIC2010 data + the larger
# synthesized behavioral dataset) -- with 9 payload features and 8
# behavior features, the tiny 11-example sample set is too small to
# train reliably. Run generate_behavior_dataset.py first if you haven't,
# so data/behavior_dataset.csv exists.
payload_model = train_payload_model_from_csic()
behavior_model = train_behavior_model_from_dataset()

# A super simple in-memory tracker of "recent activity per IP" so we can
# compute requests_per_min, failed_logins_last_15min, time since the
# last request, and whether the browser/device changed, in real time.
# In a real system this would be Redis or a database -- a plain dict is
# fine for a local demo.
latest_evidence = {}
activity_log = {}   # { ip: {"requests": [...], "failed_logins": [...], "last_time": t, "last_user_agent": str} }


def get_session_features(ip: str, is_login_attempt: bool, login_failed: bool = False) -> list:
    """
    Builds the 8 behavior features Layer 2 expects, using simple demo
    logic instead of a real user-profile database:
      [hour_of_day, geo_distance_km, new_device, requests_per_min,
       failed_logins_last_15min, travel_speed_kmh,
       time_since_last_login_min, user_agent_changed]

    For a local demo we don't have real geo/device data, so those are
    hardcoded to "normal" (0) unless you pass special query params to
    simulate an attack -- see test_requests.py for examples.
    """
    now = time.time()
    log = activity_log.setdefault(ip, {"requests": [], "failed_logins": [],
                                        "last_time": None, "last_user_agent": None})

    # --- time since last request from this IP (used for time_since_last_login_min) ---
    if log["last_time"] is None:
        minutes_since_last = 1440.0  # no prior request seen -- treat as "a day ago" (neutral, not suspicious)
    else:
        minutes_since_last = round((now - log["last_time"]) / 60, 1)

    # --- did the browser/device fingerprint change since the last request? ---
    current_user_agent = request.headers.get("User-Agent", "unknown")
    if log["last_user_agent"] is None:
        user_agent_changed = 0  # first request seen -- nothing to compare against yet
    else:
        user_agent_changed = 1 if current_user_agent != log["last_user_agent"] else 0
    # allow a query param to simulate this for demo/testing purposes too
    user_agent_changed = int(request.args.get("simulate_ua_change", user_agent_changed))

    log["last_time"] = now
    log["last_user_agent"] = current_user_agent

    log["requests"].append(now)
    if is_login_attempt and login_failed:
        log["failed_logins"].append(now)

    # keep only the last 15 minutes of activity
    log["requests"] = [t for t in log["requests"] if now - t < 900]
    log["failed_logins"] = [t for t in log["failed_logins"] if now - t < 900]

    # requests in the last 60 seconds -> requests_per_min
    requests_last_min = len([t for t in log["requests"] if now - t < 60])

    # allow query params to simulate a suspicious session for demo purposes
    new_device = int(request.args.get("simulate_new_device", 0))
    geo_distance_km = float(request.args.get("simulate_geo_km", 0))
    travel_speed_kmh = float(request.args.get("simulate_travel_speed", 0))
    hour_of_day = time.localtime().tm_hour

    return [
        hour_of_day,
        geo_distance_km,
        new_device,
        requests_last_min,
        len(log["failed_logins"]),
        travel_speed_kmh,
        minutes_since_last,
        user_agent_changed,
    ]


def security_check(request_str: str, is_login_attempt: bool = False, login_failed: bool = False):
    """Runs the request through your fusion pipeline and returns the result dict."""
    session.setdefault("tracker_id", secrets.token_hex(16))
    ip = session["tracker_id"]
    session_features = get_session_features(ip, is_login_attempt, login_failed)
    result = evaluate_request(payload_model, behavior_model, request_str, session_features)
    # Numeric evidence only; raw payloads/passwords never enter the LLM prompt.
    latest_evidence[ip] = {k: result[k] for k in ("payload_risk", "behavior_risk", "fused_risk", "response", "triggered_rule", "shap")}
    return result


@app.post("/api/explain")
def local_llm_explanation():
    from explainability import narrate
    evidence = latest_evidence.get(session.get("tracker_id"))
    if evidence is None:
        return jsonify({"status":"no_result", "text":"Run a request first."}), 400
    return jsonify(narrate(evidence))


@app.post("/api/reset")
def reset_session():
    """Reset only this browser session, never other users on the same IP."""
    tracker_id = session.get("tracker_id")
    if tracker_id:
        activity_log.pop(tracker_id, None)
        latest_evidence.pop(tracker_id, None)
    return jsonify({"status": "reset"})


@app.errorhandler(ValueError)
def invalid_simulation(error):
    return jsonify({"status": "invalid_input", "error": "Invalid simulation parameter"}), 400


# -----------------------------------------------------------------
# ENDPOINT 0: / -- the web interface (form + report view)
# -----------------------------------------------------------------
@app.route("/")
def home():
    return render_template("index.html")


# -----------------------------------------------------------------
# ENDPOINT 1: /login
# -----------------------------------------------------------------
@app.route("/login", methods=["GET", "POST"])
def login():
    username = request.values.get("username", "")
    password = request.values.get("password", "")
    # matches the "METHOD /path?params" format the model was trained on
    # (app.py used to build this without a method/path prefix, which
    # caused the model to misclassify plain logins as malicious -- see
    # the project notes on the train/serve mismatch fix)
    request_str = f"POST /login?username={username}&password={password}"

    # For this demo, treat "wrongpass" as a failed login so you can
    # simulate brute-force by hitting this endpoint repeatedly.
    login_failed = (password != "correct_password")

    result = security_check(request_str, is_login_attempt=True, login_failed=login_failed)

    if result["response"] == "BLOCK":
        return jsonify({"status": "blocked", "security_result": result}), 403
    elif result["response"] == "STEP_UP_MFA":
        return jsonify({"status": "mfa_required", "security_result": result}), 401
    elif result["response"] == "RATE_LIMIT":
        return jsonify({"status": "rate_limited", "security_result": result}), 429
    else:
        # Normal app logic would check the password here
        return jsonify({"status": "login_ok" if not login_failed else "wrong_password",
                         "security_result": result}), 200


# -----------------------------------------------------------------
# ENDPOINT 2: /search
# -----------------------------------------------------------------
@app.route("/search", methods=["GET"])
def search():
    query = request.args.get("q", "")
    # matches the "METHOD /path?params" format the model was trained on
    request_str = f"GET /search?q={query}"

    result = security_check(request_str)

    if result["response"] == "BLOCK":
        return jsonify({"status": "blocked", "security_result": result}), 403
    elif result["response"] == "STEP_UP_MFA":
        return jsonify({"status": "mfa_required", "security_result": result}), 401
    elif result["response"] == "RATE_LIMIT":
        return jsonify({"status": "rate_limited", "security_result": result}), 429
    else:
        # Normal app logic would run the actual search here
        return jsonify({"status": "search_ok", "results": [f"Result for '{query}'"],
                         "security_result": result}), 200


if __name__ == "__main__":
    print("Starting demo app on http://127.0.0.1:5000")
    print("Try:  http://127.0.0.1:5000/search?q=hello")
    print("Or:   http://127.0.0.1:5000/search?q=' OR 1=1 --")
    app.run(host="0.0.0.0", debug=False, port=int(os.environ.get("PORT", "5000")))
