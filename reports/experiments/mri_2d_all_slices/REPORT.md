# Expérience A — bloquée avant inférence

Date de l’audit : 2026-12-25
Statut : BLOQUÉE — aucune prédiction effectuée

## Motif bloquant

Le dataset LGG MRI requis n’est pas accessible dans les emplacements locaux examinés. Aucun dossier `kaggle_3m` ou `lgg-mri-segmentation` n’a été trouvé sous Téléchargements ni dans le projet. La recherche locale de TIFF (`.tif`, `.tiff`) sous Téléchargements n’a renvoyé aucun fichier.

Le seul `data.csv` trouvé sous Téléchargements est `C:\Users\dell\Downloads\archive\data.csv` : 569 lignes et 33 colonnes de caractéristiques de tumeurs du sein (colonnes `radius_mean`, `texture_mean`, etc.). Ce n’est pas le `data.csv` LGG de 109 patients et il ne peut pas servir à cette expérience.

PyTorch et torchvision sont absents des environnements locaux examinés (`.venv_tcga`, `.venv312`; Python 3.12.10). Les poids ne peuvent donc pas être chargés dans ces environnements. L’absence du dataset suffit déjà à empêcher l’expérience, indépendamment de cette dépendance.

## Artefacts examinés

- Checkpoints attendus et présents : `models/exported/mri_2d/grade_cnn2d_fold0.pt` à `grade_cnn2d_fold4.pt`.
- Config attendue : `models/exported/mri_2d/fusion2d_config.json`.
- `models/exported/mri_2d/patients_oof.csv` contient des sorties OOF préexistantes et n’a pas été utilisé comme prédiction sur toutes les coupes.

Les checkpoints n’ont pas été chargés ni modifiés. Aucun entraînement, fine-tuning ou calcul de prédiction n’a été exécuté.

## Artefacts de résultats non produits

Les CSV par coupe et par patient, métriques, matrices de confusion et graphiques ROC ne sont pas produits : sans images, leur création donnerait des fichiers vides ou des résultats fabriqués. Aucun seuil n’a été ajusté.

## Conditions pour reprendre

1. Rendre accessible localement le dataset exact LGG MRI, notamment `kaggle_3m/data.csv` et les dossiers patients contenant toutes les images et masques TIFF correspondants. Le fichier `data.csv` seul ne suffit pas.
2. Fournir un environnement de calcul avec les versions compatibles de PyTorch, torchvision et Pillow, sans remplacer les checkpoints.
3. Reprendre le protocole prévu : reconstruire les 109 patients, labels et folds comme dans `C:\Users\dell\Downloads\photo2dnew.ipynb`; transmettre toutes les images des patients du fold k au checkpoint k; n’utiliser les masques qu’après prédiction pour stratifier l’analyse.
4. Produire ensuite les fichiers de résultats dans ce dossier, sans toucher aux artefacts originaux.

Cette expérience n’est pas une validation clinique et ne valide pas la fusion.
