"""Run from the project folder with .venv312 activated."""
import json
import sys
from explainability import narrate

result = narrate({
    'payload_risk':1.0, 'behavior_risk':0.2, 'fused_risk':0.68,
    'response':'BLOCK', 'triggered_rule':'INDIVIDUAL_MODEL_OVERRIDE',
    'shap':{'payload':{'status':'ok','units':'malicious-class probability',
                      'top_features':[{'feature':'xss_keyword_count','value':2,'contribution':0.3}]}}
})
print(json.dumps(result, indent=2))
sys.exit(0 if result['status']=='ok' else 1)
