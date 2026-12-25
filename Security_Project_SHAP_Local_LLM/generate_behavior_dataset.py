"""
SYNTHETIC BEHAVIORAL DATASET GENERATOR
========================================
No public, real-world dataset exists that matches your exact scenario
(per-user login/session behavior labeled as normal vs. account-takeover-
style anomaly) -- this is a well-known gap, and it's fine to synthesize
one for a student project as long as you say so honestly in your report.

This script simulates 50 "users," each with their own normal login
pattern (usual hours, usual location, usual device), then generates:
  - Normal login events: consistent with that user's own pattern
  - Anomalous login events: simulate account takeover / credential
    stuffing / bot behavior -- new device, large geo jump, impossible
    travel speed, odd hours, failed-login bursts, high request rate,
    browser/device fingerprint changes

Columns generated (matches Layer 2's feature order):
  [hour_of_day, geo_distance_km, new_device, requests_per_min,
   failed_logins_last_15min, travel_speed_kmh,
   time_since_last_login_min, user_agent_changed]
plus a `label` column (0=normal, 1=anomalous) -- used ONLY for
evaluation, since Isolation Forest is trained unsupervised on
normal data only.
"""

import csv
import random

random.seed(42)

NUM_USERS = 50
NORMAL_EVENTS_PER_USER = 16     # ~800 normal events total
ANOMALOUS_EVENTS_TOTAL = 200    # attacks are rarer than normal traffic


def travel_speed_kmh(geo_distance_km: float, minutes_since_last_login: float) -> float:
    hours = max(minutes_since_last_login, 1) / 60
    return round(geo_distance_km / hours, 1)


def generate_normal_event(user_profile: dict) -> list:
    # hour clusters around the user's usual login hour
    hour = int(round(random.gauss(user_profile["home_hour"], 2))) % 24

    # usually logs in from near their home location; small variance
    geo_distance_km = max(0, round(random.gauss(2, 2), 1))

    # occasionally a legitimate new device (e.g. new phone), but rare
    new_device = 1 if random.random() < 0.04 else 0

    # normal browsing speed
    requests_per_min = max(1, round(random.gauss(3, 1.5)))

    # failed logins are rare for genuine users (typo now and then)
    failed_logins = 1 if random.random() < 0.08 else 0

    # time since last login is usually hours to days -> low travel speed
    minutes_since_last_login = random.uniform(120, 4000)
    speed = travel_speed_kmh(geo_distance_km, minutes_since_last_login)

    # browser/OS usually stays the same for a genuine user; rarely changes
    # (e.g. after a browser update or switching from phone to laptop)
    user_agent_changed = 1 if random.random() < 0.03 else 0

    return [hour, geo_distance_km, new_device, requests_per_min, failed_logins,
            speed, round(minutes_since_last_login, 1), user_agent_changed]


def generate_anomalous_event() -> list:
    attack_type = random.choice(["account_takeover", "credential_stuffing", "slow_bot"])

    if attack_type == "account_takeover":
        # new device, big geo jump, logged in shortly after the real
        # user's last session -> impossible travel speed
        hour = random.randint(0, 23)
        geo_distance_km = round(random.uniform(500, 15000), 1)
        new_device = 1
        requests_per_min = max(1, round(random.gauss(5, 3)))
        failed_logins = random.choice([0, 1, 2])
        minutes_since_last_login = random.uniform(1, 15)  # very short gap
        speed = travel_speed_kmh(geo_distance_km, minutes_since_last_login)
        user_agent_changed = 1  # attacker's device/browser differs from the real user's

    elif attack_type == "credential_stuffing":
        # many failed attempts in a short window, high request rate,
        # often odd hours, new device
        hour = random.choice(list(range(0, 6)) + list(range(22, 24)))
        geo_distance_km = round(random.uniform(50, 3000), 1)
        new_device = 1
        requests_per_min = random.randint(20, 80)
        failed_logins = random.randint(4, 15)
        minutes_since_last_login = random.uniform(30, 500)
        speed = travel_speed_kmh(geo_distance_km, minutes_since_last_login)
        user_agent_changed = 1

    else:  # slow_bot -- tries to stay under the radar, still flagged by other cues
        hour = random.randint(0, 23)
        geo_distance_km = round(random.uniform(200, 5000), 1)
        new_device = 1
        requests_per_min = max(1, round(random.gauss(4, 2)))  # deliberately not fast
        failed_logins = random.randint(2, 5)
        minutes_since_last_login = random.uniform(60, 1000)
        speed = travel_speed_kmh(geo_distance_km, minutes_since_last_login)
        user_agent_changed = random.choice([0, 1])  # sometimes spoofs a matching user agent

    return [hour, geo_distance_km, new_device, requests_per_min, failed_logins,
            speed, round(minutes_since_last_login, 1), user_agent_changed]


def build_dataset() -> list:
    rows = []

    # generate each user's "home" pattern, then their normal events
    for user_id in range(NUM_USERS):
        profile = {"home_hour": random.randint(7, 21)}
        for _ in range(NORMAL_EVENTS_PER_USER):
            event = generate_normal_event(profile)
            rows.append(event + [0])  # label 0 = normal

    # generate anomalous events (not tied to a specific user profile --
    # simulates an attacker with no prior legitimate pattern)
    for _ in range(ANOMALOUS_EVENTS_TOTAL):
        event = generate_anomalous_event()
        rows.append(event + [1])  # label 1 = anomalous

    random.shuffle(rows)
    return rows


def save_dataset(rows: list, filepath: str = "data/behavior_dataset.csv"):
    header = ["hour_of_day", "geo_distance_km", "new_device", "requests_per_min",
              "failed_logins_last_15min", "travel_speed_kmh",
              "time_since_last_login_min", "user_agent_changed", "label"]
    with open(filepath, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {filepath} "
          f"({sum(1 for r in rows if r[-1]==0)} normal, "
          f"{sum(1 for r in rows if r[-1]==1)} anomalous)")


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    dataset = build_dataset()
    save_dataset(dataset)
