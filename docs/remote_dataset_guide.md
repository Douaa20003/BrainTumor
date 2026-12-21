# Accès distant aux données

Le dataset BraTS n'est jamais téléchargé sur l'ordinateur local. Les notebooks Colab
utilisent un accès autorisé, de préférence Synapse, puis copient uniquement les sorties
prétraitées vers Google Drive.

## Sécurité

- Créer un compte et accepter les conditions officielles du dataset.
- Fournir le token Synapse uniquement via un secret Colab ou une variable de session.
- Ne jamais écrire le token dans un notebook, `.env` versionné ou commit.
- Définir `BRAIN_TUMOR_ALLOW_REMOTE=1` seulement dans Colab.
- Vérifier l'édition et les labels à partir de la documentation officielle avant traitement.

## Flux

1. `01_remote_dataset_access.ipynb` vérifie GPU, RAM, disque et permissions.
2. Le manifeste JSONL décrit les patients sans embarquer les images.
3. `02_remote_preprocessing.ipynb` traite un petit échantillon avant toute opération globale.
4. Les données préparées et les checkpoints sont sauvegardés dans Google Drive.
5. Les fichiers temporaires Colab sont supprimés après contrôle.

Les fichiers NIfTI ne sont pas supposés être lisibles en streaming : si le fournisseur ne
permet pas l'accès aléatoire, le fichier sélectionné est téléchargé temporairement en entier.
