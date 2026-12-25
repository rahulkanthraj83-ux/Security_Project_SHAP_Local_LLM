"""
LAYER 2: AUTHENTICATION / SESSION BEHAVIOR ANALYSIS
=====================================================
This layer looks at HOW a user is logging in / behaving in a session
-- not what they're sending -- and decides if it looks like the real
account owner or something suspicious (account takeover, credential
stuffing, session hijack, etc.)

How it works (step by step):
1. Each login/session becomes a row of numeric features:
   - hour of day
   - geo distance (km) from the user's usual login location
   - is this a new/unrecognized device? (0 or 1)
   - requests per minute in this session (bots are fast)
   - failed login attempts in the last 15 minutes (brute-force signal)
   - impossible-travel speed: geo_distance / time_since_last_login
     (km/h) -- e.g. logging in from Bengaluru then Berlin 5 minutes
     later implies "travelling" faster than any real flight, which is
     a much stronger signal than raw distance alone
   - time since the last login, in minutes (very short gaps combined
     with a large geo jump are what make travel "impossible")
   - did the browser/device fingerprint change since the last login?
2. We train an Isolation Forest ONLY on NORMAL behavior. Isolation
   Forest is an "anomaly detection" model -- it learns what normal
   looks like, then flags anything that doesn't fit that pattern.
3. Given a NEW session, the model outputs an anomaly score, which we
   convert into a 0-1 risk score.

Two ways to train:
  - train_behavior_model()             -- tiny 10-row hand-written sample
  - train_behavior_model_from_dataset() -- larger synthesized dataset
    (see generate_behavior_dataset.py)
"""

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import numpy as np
import csv
import os

# roughly the fastest a real human could plausibly "travel" between
# two logins (commercial flight speed with some buffer) -- anything
# well above this is treated as impossible/suspicious
MAX_PLAUSIBLE_SPEED_KMH = 900


def travel_speed_kmh(geo_distance_km: float, minutes_since_last_login: float) -> float:
    """
    Converts distance + time gap into a speed (km/h). A very high
    speed here means "impossible travel" -- the same account appears
    to have moved further than physically possible in that time.
    """
    hours = max(minutes_since_last_login, 1) / 60  # avoid divide-by-zero
    return round(geo_distance_km / hours, 1)


# -----------------------------------------------------------------
# STEP 1: Sample "normal" behavior data to train on (fallback only)
# -----------------------------------------------------------------
# Columns: [hour_of_day, geo_distance_km, new_device(0/1), requests_per_min,
#           failed_logins_last_15min, travel_speed_kmh,
#           time_since_last_login_min, user_agent_changed(0/1)]
NORMAL_LOGIN_SAMPLES = [
    [9,  2,  0, 3, 0, 4,   600, 0],
    [10, 1,  0, 2, 0, 3,   900, 0],
    [18, 5,  0, 4, 0, 6,   480, 0],
    [8,  0,  0, 2, 0, 0,  1200, 0],
    [19, 3,  0, 3, 0, 5,   700, 0],
    [11, 2,  0, 3, 1, 4,   350, 0],
    [20, 1,  0, 2, 0, 2,  1000, 0],
    [9,  4,  0, 3, 0, 5,   650, 0],
    [17, 2,  0, 4, 0, 3,   500, 0],
    [12, 1,  0, 2, 0, 2,   800, 0],
]


def train_behavior_model():
    """Trains on the tiny 10-row sample set (kept for quick demos/testing)."""
    X = np.array(NORMAL_LOGIN_SAMPLES)
    model = IsolationForest(n_estimators=100, contamination=0.1, random_state=42)
    model.fit(X)
    return model


def load_behavior_dataset(filepath: str) -> tuple:
    """Loads the synthesized dataset CSV into (X, y) arrays."""
    X, y = [], []
    with open(filepath, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            features = [
                float(row["hour_of_day"]),
                float(row["geo_distance_km"]),
                float(row["new_device"]),
                float(row["requests_per_min"]),
                float(row["failed_logins_last_15min"]),
                float(row["travel_speed_kmh"]),
                float(row["time_since_last_login_min"]),
                float(row["user_agent_changed"]),
            ]
            X.append(features)
            y.append(int(row["label"]))
    return np.array(X), np.array(y)


def train_behavior_model_from_dataset(data_dir: str = "data", verbose: bool = True):
    """
    Trains Layer 2 on the larger SYNTHESIZED behavioral dataset instead
    of the tiny 10-row sample set (see generate_behavior_dataset.py).

    Isolation Forest is trained ONLY on the NORMAL rows (label=0) --
    that's the realistic scenario, since you rarely have large labeled
    attack datasets in practice. The held-out labels (both normal and
    anomalous) are used ONLY afterwards, to evaluate how well the model
    actually separates the two -- giving you real precision/recall
    numbers for your report.

    Falls back to the tiny sample set if the CSV isn't found.
    """
    filepath = os.path.join(data_dir, "behavior_dataset.csv")

    if not os.path.exists(filepath):
        if verbose:
            print(f"[!] Behavioral dataset not found at '{filepath}' -- "
                  f"falling back to the tiny sample dataset. Run "
                  f"generate_behavior_dataset.py first.")
        return train_behavior_model()

    X, y = load_behavior_dataset(filepath)

    # split into train/test BEFORE separating normal/anomalous, so the
    # test set is a realistic mix neither the model nor we have "seen"
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    # Isolation Forest only ever trains on the NORMAL rows of the
    # training split -- it never sees a labeled attack during training
    X_train_normal = X_train_full[y_train_full == 0]

    model = IsolationForest(n_estimators=150, contamination=0.05, random_state=42)
    model.fit(X_train_normal)

    if verbose:
        # IsolationForest.predict() returns 1 for normal, -1 for anomaly
        raw_preds = model.predict(X_test)
        y_pred = np.where(raw_preds == -1, 1, 0)  # convert to our label convention

        acc = accuracy_score(y_test, y_pred)
        print(f"[Layer 2] Trained on {len(X_train_normal)} normal sessions, "
              f"tested on {len(X_test)} (mixed normal + anomalous).")
        print(f"[Layer 2] Test accuracy: {acc:.3f}")
        print(classification_report(y_test, y_pred, target_names=["normal", "anomalous"]))

    return model


# -----------------------------------------------------------------
# STEP: Use the model to score a NEW session
# -----------------------------------------------------------------
def predict_behavior_risk(model, session_features: list) -> dict:
    """
    session_features = [hour_of_day, geo_distance_km, new_device(0/1),
                         requests_per_min, failed_logins_last_15min,
                         travel_speed_kmh, time_since_last_login_min,
                         user_agent_changed(0/1)]
    Returns a risk score between 0 (normal) and 1 (highly anomalous).
    """
    X = np.array([session_features])

    # decision_function: higher = more normal, lower/negative = more anomalous
    raw_score = model.decision_function(X)[0]

    # convert raw_score into a clean 0-1 risk range
    # (raw_score usually falls roughly between -0.5 and 0.5)
    risk_score = 1 / (1 + np.exp(raw_score * 6))  # sigmoid-style squashing
    risk_score = float(np.clip(risk_score, 0, 1))

    feature_names = ["hour_of_day", "geo_distance_km", "new_device",
                      "requests_per_min", "failed_logins_last_15min", "travel_speed_kmh",
                      "time_since_last_login_min", "user_agent_changed"]
    feature_values = dict(zip(feature_names, session_features))

    return {
        "risk_score": round(risk_score, 3),
        "features": feature_values
    }


# -----------------------------------------------------------------
# Quick test if you run this file directly
# -----------------------------------------------------------------
if __name__ == "__main__":
    model = train_behavior_model_from_dataset(data_dir="data")

    print(f"\n(For reference, anything above {MAX_PLAUSIBLE_SPEED_KMH} km/h travel "
          f"speed is physically impossible for a real login.)\n")

    # [hour, geo_km, new_device, req_per_min, failed_logins, travel_speed_kmh,
    #  time_since_last_login_min, user_agent_changed]
    test_sessions = [
        [10, 2, 0, 3, 0, 4, 700, 0],           # normal-looking login
        [3, 8000, 1, 45, 6, 96000, 5, 1],      # 3 AM, new device, huge geo jump,
                                                 # impossible travel speed, failed
                                                 # attempts, logged in 5 min after
                                                 # last session, browser changed too
        [14, 1, 0, 2, 0, 2, 600, 0],           # normal-looking login
    ]

    for session in test_sessions:
        result = predict_behavior_risk(model, session)
        print(f"Session: {session}")
        print(f"  -> Risk score: {result['risk_score']}")
        print(f"  -> Features:   {result['features']}\n")
