# BRAIN COUNCIL AI

Prototype Streamlit d'aide à l'analyse de données de recherche. Ne constitue pas un dispositif médical.

## Démarrage

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
streamlit run app/streamlit_app.py
```

Les données SQLite sont créées dans `data/brain_council.sqlite3` (modifiable via `BRAIN_COUNCIL_DB`). Ollama facultatif : définir `OLLAMA_URL` et `OLLAMA_MODEL`, puis démarrer Ollama localement. MCP facultatif : `pip install -e ".[mcp]"`, puis `python -m brain_tumor_ai.services.mcp_server` avec `PYTHONPATH=src`.

## Modèles

Les artefacts copiés sont dans `models/`. TCGA accepte un CSV doté des noms de colonnes exacts des 100 caractéristiques du modèle choisi; les features manquantes entraînent une erreur. Les prédictions IRM restent désactivées dans l’interface jusqu’à validation de l’architecture et du preprocessing de checkpoints. Les fichiers de performance exportés décrivent les évaluations d’origine et ne sont pas recalculés ici.
