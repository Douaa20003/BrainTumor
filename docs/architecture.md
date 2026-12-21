# Architecture logicielle

```mermaid
flowchart LR
  S[Synapse autorisé] --> M[Manifeste cloud]
  M --> P[Prétraitement Colab]
  P --> D[Google Drive]
  D --> T[Entraînement GPU]
  T --> E[Évaluation test]
  E --> A[Streamlit local CPU]
```

Le dépôt contient le même code Python pour Ubuntu et Colab. Les chemins, les secrets et la
disponibilité GPU sont fournis par configuration d'environnement.
