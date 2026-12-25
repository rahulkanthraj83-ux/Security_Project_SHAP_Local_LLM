"""Standard-library live verification. Start python app.py in another terminal."""
import json
import os
import sys
import http.cookiejar
from urllib.request import build_opener, HTTPCookieProcessor, Request
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError

BASE = os.environ.get('GATEWAY_URL', 'http://127.0.0.1:5000')

def client():
    return build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))

def call(c, path, values=None):
    body = urlencode(values).encode() if values is not None else None
    try:
        r = c.open(Request(BASE + path, data=body), timeout=20)
    except HTTPError as e:
        r = e
    return r.code, json.loads(r.read())

def main():
    c = client()
    rows = []
    cases = [
        ('Normal search', '/search?' + urlencode({'q':'laptop'}), None, {200}),
        ('Normal login', '/login', {'username':'john','password':'correct_password'}, {200}),
        ('SQL injection', '/search?' + urlencode({'q':"' OR 1=1 --"}), None, {403}),
        ('XSS', '/search?' + urlencode({'q':'<script>alert(1)</script>'}), None, {403}),
        ('Traversal', '/search?' + urlencode({'q':'../../../../etc/passwd'}), None, {403}),
        ('Command injection', '/search?' + urlencode({'q':'127.0.0.1;cat /etc/passwd'}), None, {403}),
        ('Double-encoded command', '/search?' + urlencode({'q':'127.0.0.1%253Bcat%2520/etc/passwd'}), None, {403}),
        ('Impossible travel', '/login?simulate_new_device=1&simulate_geo_km=8000&simulate_travel_speed=96000', {'username':'john','password':'correct_password'}, {401,403}),
        ('Combined attack', '/search?' + urlencode({'q':'<script>alert(1)</script>','simulate_new_device':1,'simulate_geo_km':8000,'simulate_travel_speed':96000}), None, {403}),
        ('Invalid simulation input', '/search?q=hello&simulate_new_device=bad', None, {400}),
    ]
    for name, path, data, expected in cases:
        call(c, '/api/reset', {})
        code, result = call(c, path, data)
        sec = result.get('security_result', {})
        ok = code in expected
        if data and 'password' in data:
            ok = ok and data['password'] not in sec.get('request','')
        row = {'test': name, 'http': code, 'action': sec.get('response'), 'payload_risk':sec.get('payload_risk'), 'behavior_risk':sec.get('behavior_risk'), 'fused_risk':sec.get('fused_risk'), 'rule':sec.get('triggered_rule'), 'pass':ok}
        rows.append(row)
        print(json.dumps(row))
    call(c, '/api/reset', {})
    for _ in range(5):
        code, result = call(c, '/login', {'username':'john','password':'wrongpass'})
    rows.append({'test':'Five failed logins floor','http':code,'pass':code in {429,401,403}})
    # A different cookie session on the same IP must not inherit failures.
    code, result = call(client(), '/login', {'username':'john','password':'correct_password'})
    rows.append({'test':'Shared-IP clean user isolation','http':code,'pass':code == 200 and result['security_result']['session_features'][4] == 0})
    for row in rows[-2:]: print(json.dumps(row))
    with open('live_test_results.json','w') as f: json.dump(rows,f,indent=2)
    passed = sum(r['pass'] for r in rows)
    print(f'\n{passed}/{len(rows)} checks passed. These are demonstration cases, not a general detection benchmark.')
    return 0 if passed == len(rows) else 1

if __name__ == '__main__':
    try:
        sys.exit(main())
    except URLError as exc:
        print('Start python app.py in Command Prompt 1 first:', exc)
        sys.exit(1)
