import json
import unittest
from unittest.mock import patch
import numpy as np
from layer1_payload_classifier import train_payload_model, extract_features
from layer2_behavior_detector import train_behavior_model
from explainability import explain_models, narrate

class ExplainabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p=train_payload_model();cls.b=train_behavior_model()
        cls.result=explain_models(cls.p,cls.b,'GET /search?q=<script>alert(1)</script>',[10,0,0,1,0,0,1440,0])
    def test_payload_shap_additivity(self):
        s=self.result['payload']
        self.assertEqual(s['status'],'ok')
        self.assertAlmostEqual(s['reconstructed_output'],s['explained_output'],places=6)
    def test_behavior_is_path_length_not_probability(self):
        s=self.result['behavior']
        self.assertEqual(s['status'],'ok')
        self.assertIn('path length',s['units'])
        self.assertEqual(len(s['all_features']),8)
    def test_real_ollama_protocol_with_stubbed_transport(self):
        # Contract test only: NOT evidence of real model inference.
        from io import BytesIO
        evidence={'response':'BLOCK','triggered_rule':'COMMAND_INJECTION_RULE','shap':self.result}
        with patch('explainability.urlopen', return_value=BytesIO(json.dumps({'message':{'content':'Policy blocked this request.'}}).encode())) as call:
            result=narrate(evidence)
            req=call.call_args.args[0]
            self.assertEqual(req.full_url,'http://127.0.0.1:11434/api/chat')
            body=json.loads(req.data)
            self.assertFalse(body['stream'])
            self.assertEqual(result['source'],'local_ollama')
    def test_llm_unavailable_is_not_faked(self):
        with patch('explainability.urlopen',side_effect=OSError('unavailable')):
            self.assertEqual(narrate({})['source'],'none')
    def test_model_scores_unchanged(self):
        x=extract_features('GET /search?q=laptop')
        before=self.p.predict_proba([x]).copy()
        explain_models(self.p,self.b,'GET /search?q=laptop',[10,0,0,1,0,0,1440,0])
        np.testing.assert_array_equal(before,self.p.predict_proba([x]))

if __name__=='__main__':unittest.main(verbosity=2)
