# Configuration locale

Copiez `.env.example` vers `.env` et remplissez uniquement les coordonnées de contact et URLs de réseaux que vous contrôlez. L’application affiche les réseaux uniquement quand une URL `http://` ou `https://` est fournie. Aucun compte officiel n’est préconfiguré.

`BRAIN_COUNCIL_DB` permet de déplacer la base SQLite. La base locale est ignorée par Git.

Ollama utilise le service Python dans `src/brain_tumor_ai/services/ollama.py`. Par défaut, le modèle est `qwen2.5:3b`; `OLLAMA_URL` et `OLLAMA_MODEL` permettent de sélectionner une installation locale différente.

Les inférences TCGA demandent les dépendances déclarées dans `pyproject.toml` et un CSV présentant exactement les colonnes sauvegardées dans `models/exported/tcga/selected_features.json`. Aucune valeur manquante n’est imputée par l’interface.
