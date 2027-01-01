# Données d’entrée requises pour les pipelines TCGA

## Conclusion de l’audit local

Les artefacts exportés suffisent à établir les **noms et l’ordre des colonnes attendues par les pipelines sauvegardés**. Ils ne permettent pas de retrouver la provenance scientifique de la matrice d’entraînement. Aucun jeu de patients TCGA brut exploitable, manifeste de cohorte, fichier de plateforme, ni script local de préparation TCGA n’a été trouvé dans le projet ou dans les emplacements locaux examinés.

En conséquence, la source exacte (cohorte/source de téléchargement), la plateforme de mesure et sa version, le génome de référence éventuel, les unités, les conventions de codage et les transformations amont ne peuvent pas être affirmés à partir des fichiers présents. Il ne faut donc pas remplacer la matrice par un autre export TCGA ou une autre plateforme en se fondant uniquement sur les noms de colonnes.

## Sources locales examinées et limites

- `models/exported/tcga/metadata.json` décrit les paramètres d’export et d’évaluation (dont 100 variables sélectionnées et cinq folds), mais ne documente ni dataset, ni chemin d’origine, ni plateforme.
- `models/exported/tcga/selected_features.json` fournit les 100 noms de variables conservées en sortie du prétraitement pour chaque cible. **Ce n’est pas le schéma brut d’entrée.**
- Les trois pipelines `.joblib` exposent leurs noms bruts via `named_steps["preprocessing"].feature_names_in_`.
- Le notebook `BrainTumor_Ai_pynb.ipynb` mentionne `/content/drive/MyDrive/BrainTumor_Project/genomics`, mais la sortie enregistrée indique que ce dossier est introuvable. Une autre sortie parle de `features/brats_irm_features.csv`, qui concerne des caractéristiques d’imagerie BraTS, pas une matrice moléculaire TCGA.
- Les dossiers locaux `data/raw/`, `data/processed/` et `data/splits/` ne contiennent pas de matrice patient. Le fichier `tcga_idh_template.csv` trouvé dans Téléchargements ne contient aucune ligne patient et ne présente qu’un sous-ensemble de colonnes sélectionnées; ce n’est pas une entrée d’inférence valide.

Ces éléments ne constituent pas une provenance exacte des données ayant servi à l’entraînement. La provenance devra être récupérée depuis le Drive/les exports originaux ou le code de préparation utilisé lors de l’entraînement.

## Schéma brut effectivement requis

Les nombres ci-dessous ont été lus dans les préprocesseurs ajustés des artefacts exportés :

| Pipeline | Colonnes moléculaires brutes attendues |
| --- | ---: |
| IDH | 34 306 |
| MGMT | 34 310 |
| GRADE | 34 310 |

Les schémas MGMT et GRADE sont identiques. Le schéma IDH correspond à ce schéma commun sans les quatre colonnes suivantes : `CNA_IDH1`, `CNA_IDH2`, `MUT_IDH1`, `MUT_IDH2`. Le schéma commun contient donc 34 310 colonnes; IDH n’en consomme que 34 306. Les noms observés emploient les préfixes `MUT_` et `CNA_`; ces préfixes ne suffisent pas à établir la plateforme, l’unité ou la signification des codages de valeurs.

L’ordre est celui de `feature_names_in_` pour le pipeline visé. Le script de validation peut réaligner les colonnes par nom, mais un export de données doit garder les noms exacts, uniques et sans renommage. Les noms et l’ordre complets peuvent être extraits avec le code ci-dessous, exécuté depuis la racine du projet dans `.venv_tcga` :

```python
import sys
from pathlib import Path
import joblib

folder = Path("models/exported/tcga").resolve()
sys.path.insert(0, str(folder))
import __main__
from custom_transformers import ExactDuplicateRemover, OmicsPreprocessor
__main__.ExactDuplicateRemover = ExactDuplicateRemover
__main__.OmicsPreprocessor = OmicsPreprocessor

for target in ("idh", "mgmt", "grade"):
    pipeline = joblib.load(folder / f"{target}_model.joblib")
    prep = pipeline.named_steps["preprocessing"]
    print(f"{target}: {len(prep.feature_names_in_)} colonnes brutes")
    print(list(prep.feature_names_in_))
```

Les noms produits par `preprocessing.get_feature_names_out()` ont été vérifiés contre les 100 noms de cible correspondants dans `selected_features.json`. Cela confirme les sorties du prétraitement exporté, pas la provenance ni les unités des variables brutes.

## Prétraitement inclus dans les pipelines

Le prétraitement exporté applique, dans cet ordre, la suppression de colonnes exactement dupliquées (`ExactDuplicateRemover`), l’imputation médiane (`SimpleImputer`), la suppression des variables de variance nulle (`VarianceThreshold`) et la sélection supervisée des 100 variables (`SelectKBest`, ANOVA F). Le pipeline IDH/MGMT poursuit avec une standardisation et une régression logistique; GRADE poursuit avec une forêt aléatoire.

Le CSV fourni à l’inférence doit donc contenir les valeurs brutes attendues par le pipeline. **Ne pas refaire manuellement** l’imputation, le filtrage, la sélection, la standardisation ou toute autre transformation incluse dans le pipeline. La présence d’un imputer ajusté ne justifie pas de remplacer arbitrairement les codes manquants ou les valeurs non numériques en amont.

Les transformations antérieures à l’entrée du pipeline (normalisation de plateforme, conversion des mesures, agrégation d’échantillons, traitement des codes manquants ou sélection de cohorte) ne sont pas documentées dans les fichiers locaux. Elles ne peuvent pas être reconstituées de façon fiable avec le seul schéma.

## Format du fichier patient compatible

Pour tester conjointement les trois pipelines avec `scripts/test_tcga_inference.py`, fournir un CSV où :

1. chaque ligne représente une observation moléculaire de patient distincte, issue de la même définition de variables et du même traitement amont que ceux de l’entraînement;
2. les 34 310 noms du schéma MGMT/GRADE sont présents une seule fois, avec des valeurs numériques compatibles avec leur encodage d’origine;
3. les quatre colonnes IDH additionnelles sont aussi présentes dans le CSV commun, même si le pipeline IDH les ignore;
4. une colonne d’identifiant patient peut être conservée pour la traçabilité; elle ne remplace aucune colonne moléculaire et n’est pas une variable de modèle;
5. les labels réels ne sont pas nécessaires pour produire une prédiction et ne doivent pas être passés comme variables d’entrée;
6. les valeurs manquantes sont représentées comme manquantes dans le CSV, sans remplissage ad hoc. Le pipeline appliquera son imputation ajustée.

Un fichier réduit aux 100 colonnes de `selected_features.json`, un tableau de résultats/OOF, ou le CSV modèle vide ne convient pas. Ne pas fusionner des échantillons ou convertir des unités sans documentation de la procédure d’entraînement.

## Ce qui manque pour établir une compatibilité réelle

Avant de considérer un fichier patient compatible, il faut retrouver et documenter au minimum :

- la source exacte et la cohorte TCGA utilisées;
- la plateforme/assay, sa version et le dictionnaire reliant les mesures aux noms `MUT_*` / `CNA_*`;
- les unités et le codage des valeurs, ainsi que les conventions de valeurs manquantes;
- les règles d’identification et de regroupement des aliquots/échantillons par patient;
- les transformations et filtres appliqués avant l’appel au pipeline exporté;
- si disponible, le manifeste ou un extrait autorisé de la matrice d’entraînement pour vérifier les colonnes, types, plages et conventions.

Tant que ces éléments ne sont pas retrouvés, un CSV ayant seulement les 34 310 en-têtes ne suffit pas à établir une compatibilité avec les données d’entraînement. Aucune donnée patient n’a été créée ni téléchargée dans le cadre de cet audit.
