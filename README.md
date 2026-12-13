# BrainTumor AI

Prototype académique de segmentation multimodale 3D des tumeurs cérébrales sur IRM.

> **Avertissement :** ce projet est destiné à la recherche et à l'apprentissage. Il ne
> constitue pas un dispositif médical et ne doit pas être utilisé pour établir un diagnostic.

## Principe local/cloud

Le code, les tests et les petits exemples synthétiques sont développés localement sur CPU.
Les données BraTS, le prétraitement à grande échelle et l'entraînement sont exécutés dans
Google Colab ou un autre environnement cloud autorisé. Aucun dataset médical complet n'est
stocké dans ce dépôt.

## État du projet

Le code source, les configurations, les tests, les notebooks et les points d'entrée
de l'application sont préparés. Les seules actions volontairement laissées à exécuter
sont l'authentification au dataset officiel, le traitement des données réelles et
l'entraînement GPU. Aucun score n'est disponible avant ces opérations.

## Développement local

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e ".[dev]"
python3 -m pytest
```

Les dépendances médicales et de deep learning sont optionnelles et doivent être installées
dans Colab ou après vérification de la capacité disque disponible.

## Organisation

- `src/brain_tumor_ai/` : code réutilisable local et Colab ;
- `configs/` : paramètres indépendants de la machine ;
- `notebooks/` : exploration locale et notebooks Colab ;
- `tests/` : tests CPU avec données synthétiques ;
- `data/` : points d'entrée locaux, sans données médicales versionnées ;
- `models/`, `results/`, `reports/` : sorties ignorées par Git.
