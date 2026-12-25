"""
CSIC2010 PARSER
================
The raw CSIC2010 files are formatted as raw HTTP request text, with each
request separated by blank lines. This script extracts just the
meaningful part for Layer 1 -- the request line (method + path + query
string) plus the POST body if present -- since that's where SQLi/XSS/
attack payloads actually live.

Actual file structure (verified against the raw data):
    GET/POST <url> HTTP/1.1
    Header: value
    Header: value
    ...
    <blank line>
    [body line, only present for POST requests]
    <blank line>
    <next request starts>
"""

import re


def parse_csic_file(filepath: str) -> list:
    """
    Returns a list of request strings (method + path + query + body)
    parsed out of a raw CSIC2010 traffic file.
    """
    with open(filepath, "r", encoding="latin-1") as f:
        lines = f.read().split("\n")

    request_pattern = re.compile(r"^(GET|POST|PUT)\s+(\S+)\s+HTTP")

    parsed = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i].strip()
        match = request_pattern.match(line)
        if not match:
            i += 1
            continue

        method, url = match.groups()
        i += 1

        # skip past headers until we hit the blank line that ends them
        while i < n and lines[i].strip() != "":
            i += 1
        i += 1  # skip the blank line itself

        # check for a body line (only POST requests have one): a single
        # non-empty line that isn't itself the start of the next request
        body = ""
        if i < n and lines[i].strip() != "" and not request_pattern.match(lines[i].strip()):
            body = lines[i].strip()
            i += 1

        combined = f"{method} {url}"
        if body:
            combined += f"&{body}" if "?" in url else f"?{body}"

        parsed.append(combined)

    return parsed


def build_csic_dataset(data_dir: str, max_normal: int = 3000, max_anomalous: int = 3000) -> list:
    """
    Loads normal + anomalous requests and returns a list of
    (request_str, label) tuples -- label 0 = normal, 1 = malicious.
    Capped at max_normal/max_anomalous each to keep training fast for
    a student project (the full dataset has 800k+ lines of raw text).
    """
    normal = parse_csic_file(f"{data_dir}/normalTrafficTraining.txt")[:max_normal]
    anomalous = parse_csic_file(f"{data_dir}/anomalousTrafficTest.txt")[:max_anomalous]

    dataset = [(req, 0) for req in normal] + [(req, 1) for req in anomalous]
    return dataset


if __name__ == "__main__":
    dataset = build_csic_dataset("data", max_normal=5, max_anomalous=5)
    print(f"Loaded {len(dataset)} sample requests for a quick check:\n")
    for req, label in dataset:
        tag = "MALICIOUS" if label == 1 else "normal"
        print(f"[{tag}] {req[:120]}")
