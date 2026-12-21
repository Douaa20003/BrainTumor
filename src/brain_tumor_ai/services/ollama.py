import os, urllib.request, json

def ask(prompt):
    if not prompt.strip(): raise RuntimeError("Saisissez une question.")
    req=urllib.request.Request(os.getenv("OLLAMA_URL","http://localhost:11434/api/generate"),data=json.dumps({"model":os.getenv("OLLAMA_MODEL","qwen2.5:3b"),"prompt":prompt,"stream":False}).encode(),headers={"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req,timeout=120) as r:return json.loads(r.read())['response']
    except Exception as e: raise RuntimeError(f"Ollama indisponible ou modèle absent : {e}")
