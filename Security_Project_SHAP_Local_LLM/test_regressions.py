"""Offline regressions; uses sample payload model, NOT a CSIC evaluation."""
import unittest
from unittest.mock import patch
import layer1_payload_classifier as l1
import layer2_behavior_detector as l2
with patch.object(l1, 'train_payload_model_from_csic', side_effect=l1.train_payload_model), patch.object(l2, 'train_behavior_model_from_dataset', side_effect=l2.train_behavior_model):
    import app as server

class RegressionTests(unittest.TestCase):
    def setUp(self):
        server.activity_log.clear()
        self.a = server.app.test_client()
        self.b = server.app.test_client()
    def test_shared_ip_isolation(self):
        self.a.get('/search?q=laptop')
        self.b.get('/search?q=laptop')
        self.assertEqual(len(server.activity_log), 2)
    def test_reset_is_scoped(self):
        self.a.get('/search?q=laptop')
        self.b.get('/search?q=laptop')
        self.a.post('/api/reset')
        self.assertEqual(len(server.activity_log), 1)
    def test_failed_login_not_shared(self):
        self.a.post('/login', data={'username':'a','password':'wrong'})
        r=self.b.post('/login', data={'username':'b','password':'correct_password'}).get_json()
        self.assertEqual(r['security_result']['session_features'][4], 0)
    def test_encoded_features(self):
        self.assertEqual(l1.extract_features("GET /search?q=%253Cscript%253Ealert(1)%253C/script%253E"), l1.extract_features("GET /search?q=<script>alert(1)</script>"))
    def test_bad_simulation(self):
        self.assertEqual(self.a.get('/search?q=hi&simulate_new_device=bad').status_code,400)
    def test_report_escapes_payload(self):
        from pathlib import Path
        html=Path('templates/index.html').read_text()
        self.assertIn('${escapeHtml(result.request)}',html)
    def test_impossible_travel_floor(self):
        from fusion_demo import apply_rule_floors
        self.assertEqual(apply_rule_floors('ALLOW',{'travel_speed_kmh':96000,'new_device':1,'failed_logins_last_15min':0}), 'STEP_UP_MFA')

if __name__=='__main__': unittest.main(verbosity=2)
