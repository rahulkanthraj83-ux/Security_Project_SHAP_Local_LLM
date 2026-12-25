"""
FUSION LAYER: combining Layer 1 (payload risk) + Layer 2 (behavior risk)
==========================================================================
This is the actual novel part of your project. Individually:
  - Layer 1 knows nothing about the user's login behavior
  - Layer 2 knows nothing about what request content was sent

Here we combine both risk scores into ONE unified risk score, then apply
a graduated response instead of a simple block/allow, and generate a
plain-English explanation.

How it works (step by step):
1. Get risk_score from Layer 1 (payload) for the incoming request.
2. Get risk_score from Layer 2 (behavior) for the session it came from.
3. Combine them with a WEIGHTED SUM into one fused_risk_score.
4. OVERRIDE: if EITHER layer alone is highly confident (>= 0.75), force
   BLOCK regardless of the weighted sum. Without this, a purely
   behavior-driven attack (payload risk near 0) could never
   mathematically exceed fused risk 0.4 under the weights below --
   permanently capped below both STEP_UP_MFA and BLOCK thresholds no
   matter how severe the behavioral signal is. This was always part of
   the intended design but had to be added explicitly -- a weighted
   average alone will always dilute one very confident signal with
   another, less confident one.
5. Map fused_risk_score to a response tier: allow / rate_limit /
   step_up_mfa / block.
6. Generate a plain-English explanation using which features drove
   each layer's score (this is a simplified stand-in for the
   SHAP + LLM explainability layer you'll build in Phase 4).
"""

import re
from urllib.parse import unquote_plus

from layer1_payload_classifier import train_payload_model, train_payload_model_from_csic, predict_payload_risk
from layer2_behavior_detector import train_behavior_model, train_behavior_model_from_dataset, predict_behavior_risk, MAX_PLAUSIBLE_SPEED_KMH


# -----------------------------------------------------------------
# STEP 3: Combine the two risk scores
# -----------------------------------------------------------------
# You can tune these weights -- giving payload slightly more weight
# since malicious content is a stronger, more direct signal than
# behavioral drift alone.
PAYLOAD_WEIGHT = 0.6
BEHAVIOR_WEIGHT = 0.4

# If EITHER layer alone is this confident, force escalation regardless of
# the weighted sum (see step 4 in the module docstring above). Set to
# match the BLOCK cutoff below (0.75) so a layer that would independently
# justify a BLOCK verdict on its own can't be diluted away by averaging
# with the other, lower-risk layer.
INDIVIDUAL_OVERRIDE_THRESHOLD = 0.75


def fuse_risk_scores(payload_risk: float, behavior_risk: float) -> float:
    fused = (payload_risk * PAYLOAD_WEIGHT) + (behavior_risk * BEHAVIOR_WEIGHT)
    return round(fused, 3)


# -----------------------------------------------------------------
# STEP 5: Graduated response policy (threshold bands)
# -----------------------------------------------------------------
def get_response(fused_risk: float, payload_risk: float = 0.0, behavior_risk: float = 0.0) -> str:
    if payload_risk >= INDIVIDUAL_OVERRIDE_THRESHOLD or behavior_risk >= INDIVIDUAL_OVERRIDE_THRESHOLD:
        return "BLOCK"
    if fused_risk < 0.3:
        return "ALLOW"
    elif fused_risk < 0.5:
        return "RATE_LIMIT"
    elif fused_risk < 0.75:
        return "STEP_UP_MFA"
    else:
        return "BLOCK"


# -----------------------------------------------------------------
# STEP 6: Plain-English explanation (simplified stand-in for SHAP+LLM)
# -----------------------------------------------------------------
def explain(payload_result: dict, behavior_result: dict, fused_risk: float, response: str) -> str:
    reasons = []

    pf = payload_result["features"]
    if pf["sql_keyword_count"] > 0:
        plural = "s" if pf["sql_keyword_count"] > 1 else ""
        reasons.append(f"the request contains {pf['sql_keyword_count']} SQL-injection-style keyword{plural}")
    if pf["xss_keyword_count"] > 0:
        plural = "s" if pf["xss_keyword_count"] > 1 else ""
        reasons.append(f"the request contains {pf['xss_keyword_count']} XSS-style pattern{plural}")
    if pf["special_char_ratio"] > 0.15:
        reasons.append("the request has an unusually high ratio of special characters")
    if pf["entropy"] > 4.2 and response != "ALLOW":
        reasons.append("the request has high entropy; this is contextual evidence, not proof of an attack")
    if pf["path_traversal_count"] > 0:
        reasons.append("the request contains path traversal patterns (e.g. '../'), typical of attempts to access files outside the intended directory")
    if pf["command_injection_count"] > 0:
        reasons.append("the request combines shell metacharacters with a command-like keyword, typical of command injection attempts")
    if pf["param_count"] > 8:
        reasons.append(f"the request has an unusually high number of parameters ({pf['param_count']})")

    bf = behavior_result["features"]
    if bf["new_device"] == 1:
        reasons.append("the login came from an unrecognized device")
    if bf["geo_distance_km"] > 500:
        reasons.append(f"the login location is {bf['geo_distance_km']} km from the user's usual location")
    if bf["requests_per_min"] > 10:
        reasons.append("the session is sending requests far faster than a human would")
    if bf["failed_logins_last_15min"] >= 3:
        reasons.append(f"there were {bf['failed_logins_last_15min']} failed login attempts in the last 15 minutes (brute-force pattern)")
    if bf["travel_speed_kmh"] > MAX_PLAUSIBLE_SPEED_KMH:
        reasons.append(f"impossible travel detected -- implied speed of {bf['travel_speed_kmh']} km/h between logins, "
                        f"far beyond the {MAX_PLAUSIBLE_SPEED_KMH} km/h a real traveller could reach")
    if bf["time_since_last_login_min"] < 15 and bf["geo_distance_km"] > 100:
        reasons.append(f"this login happened only {bf['time_since_last_login_min']} minutes after the last one, despite a large location change")
    if bf["user_agent_changed"] == 1:
        reasons.append("the browser/device fingerprint changed mid-session, unlike a typical returning user")

    if not reasons:
        reasons.append("no strong individual warning signals" if response == "ALLOW" else "combined model risk or a policy floor triggered escalation")

    reason_text = "; ".join(reasons)
    return (f"Fused risk score: {fused_risk} -> Action: {response}. "
            f"Reason(s): {reason_text}.")


# -----------------------------------------------------------------
# PUTTING IT ALL TOGETHER
# -----------------------------------------------------------------
#
# RULE-BASED FLOORS (added after live testing)
# The weighted score can dilute behavior-only attacks: a login with
# impossible travel + a new device scored only 0.298 (ALLOW), and 5 rapid
# failed logins never escalated at all. Real systems treat these as hard
# rules, so we set a MINIMUM response for them. A floor can only make the
# response stricter, never weaker.
FAILED_LOGIN_LIMIT = 5   # failed logins in 15 minutes -> at least RATE_LIMIT

RESPONSE_ORDER = ["ALLOW", "RATE_LIMIT", "STEP_UP_MFA", "BLOCK"]


def apply_rule_floors(response: str, behavior_features: dict) -> str:
    floor = "ALLOW"

    # impossible travel + unrecognized device -> ask for a second factor
    if (behavior_features["travel_speed_kmh"] > MAX_PLAUSIBLE_SPEED_KMH
            and behavior_features["new_device"] == 1):
        floor = "STEP_UP_MFA"

    # many failed logins in a short time -> slow the attacker down
    elif behavior_features["failed_logins_last_15min"] >= FAILED_LOGIN_LIMIT:
        floor = "RATE_LIMIT"

    # keep whichever is stricter: the model's response or the rule floor
    if RESPONSE_ORDER.index(floor) > RESPONSE_ORDER.index(response):
        return floor
    return response


def evaluate_request(payload_model, behavior_model, request_str: str, session_features: list) -> dict:
    payload_result = predict_payload_risk(payload_model, request_str)
    behavior_result = predict_behavior_risk(behavior_model, session_features)

    fused_risk = fuse_risk_scores(payload_result["risk_score"], behavior_result["risk_score"])
    response = get_response(fused_risk, payload_result["risk_score"], behavior_result["risk_score"])
    response = apply_rule_floors(response, behavior_result["features"])
    triggered_rule = "WEIGHTED_FUSION"
    if max(payload_result["risk_score"], behavior_result["risk_score"]) >= INDIVIDUAL_OVERRIDE_THRESHOLD:
        triggered_rule = "INDIVIDUAL_MODEL_OVERRIDE"
    elif response != get_response(fused_risk):
        triggered_rule = "BEHAVIOR_SECURITY_FLOOR"
    # Explicit defense-in-depth rule; does NOT alter the model probability.
    # Limit matching to an executable shell separator followed by a command.
    decoded = request_str
    for _ in range(5):
        new = unquote_plus(decoded)
        if new == decoded:
            break
        decoded = new
    shell_pattern = r"(?:;|&&|\|\||\||`|\$\()\s*(?:cat|wget|curl|bash|sh|chmod|rm|nc|whoami|id)(?:\s|$)"
    if re.search(shell_pattern, decoded, flags=re.I):
        response = "BLOCK"
        triggered_rule = "COMMAND_INJECTION_RULE"

    explanation = explain(payload_result, behavior_result, fused_risk, response)

    # Never return submitted credentials in browser reports / API responses.
    redacted = re.sub(r"(?i)((?:password|passwd|pwd)=)[^&\s]*", r"\1[REDACTED]", request_str)
    from explainability import explain_models
    shap_evidence = explain_models(payload_model, behavior_model, request_str, session_features)
    return {
        "shap": shap_evidence,
        "request": redacted,
        "triggered_rule": triggered_rule,
        "session_features": session_features,
        "payload_risk": payload_result["risk_score"],
        "behavior_risk": behavior_result["risk_score"],
        "fused_risk": fused_risk,
        "response": response,
        "explanation": explanation,
    }


# -----------------------------------------------------------------
# DEMO: run a few example (request, session) pairs through the system
# -----------------------------------------------------------------
if __name__ == "__main__":
    # NOTE: uses the properly-trained models (real CSIC2010 data + the larger
    # synthesized behavioral dataset) rather than the tiny 11-example sample
    # set -- with 9 payload features and 8 behavior features, the tiny
    # sample set is too small to train reliably and gives inconsistent
    # results. Run generate_behavior_dataset.py first if you haven't yet,
    # so data/behavior_dataset.csv exists.
    payload_model = train_payload_model_from_csic()
    behavior_model = train_behavior_model_from_dataset()

    # session features: [hour, geo_km, new_device, req_per_min,
    #                     failed_logins_last_15min, travel_speed_kmh,
    #                     time_since_last_login_min, user_agent_changed]
    test_cases = [
        ("username=john&password=mypassword123", [10, 2, 0, 3, 0, 4, 700, 0]),
        # normal payload + normal session

        ("id=1' OR '1'='1", [10, 2, 0, 3, 0, 4, 700, 0]),
        # bad payload + normal session

        ("username=admin&password=admin123", [3, 8000, 1, 45, 6, 96000, 5, 1]),
        # clean-looking payload + brute-force + impossible-travel session

        ("comment=<script>alert(1)</script>", [3, 8000, 1, 45, 6, 96000, 5, 1]),
        # bad payload + suspicious session -> should BLOCK

        ("payload=JGVjaG8gJChjYXQgL2V0Yy9wYXNzd2Q=", [11, 2, 0, 3, 1, 4, 650, 0]),
        # encoded/obfuscated payload (high entropy) + mostly normal session

        ("GET /files?path=../../../../etc/passwd", [10, 2, 0, 3, 0, 4, 700, 0]),
        # path traversal payload + normal session
    ]

    for request_str, session_features in test_cases:
        result = evaluate_request(payload_model, behavior_model, request_str, session_features)
        print("=" * 70)
        print(f"Request: {result['request']}")
        print(f"Session: {result['session_features']}")
        print(f"Payload risk:  {result['payload_risk']}")
        print(f"Behavior risk: {result['behavior_risk']}")
        print(f"FUSED RISK:    {result['fused_risk']}  ->  RESPONSE: {result['response']}")
        print(f"Explanation:   {result['explanation']}")
    print("=" * 70)
