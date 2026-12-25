"""Run after installing Ollama and pulling the configured model."""
import json
import os
import sys
from urllib.request import urlopen
from explainability import narrate

model=os.environ.get('OLLAMA_MODEL','qwen2.5:1.5b')
try:
    with urlopen('http://127.0.0.1:11434/api/tags',timeout=5) as r:
        models=json.load(r).get('models',[])
    names=[m['name'] for m in models]
    print('Installed models:', ', '.join(names) or '(none)')
    if model not in names:
        print('Download the configured model first: ollama pull '+model)
        sys.exit(1)
except Exception as exc:
    print('Ollama is not reachable. Open Ollama, or run ollama serve.')
    sys.exit(1)

result=narrate({'payload_risk':1.0,'behavior_risk':0.2,'fused_risk':0.68,'response':'BLOCK','triggered_rule':'INDIVIDUAL_MODEL_OVERRIDE','shap':{'payload':{'units':'malicious-class probability','top_features':[{'feature':'xss_keyword_count','value':2,'contribution':0.3}]}}})
print(json.dumps(result,indent=2))
sys.exit(0 if result['status']=='ok' else 1)
