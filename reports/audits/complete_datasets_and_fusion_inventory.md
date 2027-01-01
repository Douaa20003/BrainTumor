# Inventaire complet des datasets et audit de fusion

**Projet audité :** `C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main`  
**Date :** 2027-01-01  
**Périmètre :** dépôts locaux du projet, exports, notebook(s) associés retrouvés dans Downloads/Documents, fichiers d'entraînement et chemins distants inscrits dans les notebooks. Aucune fusion, inférence ou exécution de notebook n'a été lancée pour cet audit.

## Résumé exécutif

- **Aucun des trois jeux de données bruts d'entraînement n'est stocké dans `data/raw` du dépôt courant.** Ce dossier ne contient que `.gitkeep`. `data/processed` et `data/splits` ne contiennent eux aussi que `.gitkeep`.
- **IRM 2D LGG :** le dataset existe sur la machine, mais hors du checkout, dans deux copies identiques sous `C:\Users\dell\Downloads\archive (1)\...`. Chaque copie contient 3 929 images et 3 929 masques TIFF appariés, 110 dossiers patients et `data.csv`.
- **IRM 3D UCSF-PDGM :** les volumes NIfTI bruts ne sont pas présents dans le dépôt. Le notebook indique seulement un glob Kaggle, sans chemin local ou slug précis. Le dépôt contient des exports dérivés pour 495 patients (labels, features, probabilités, splits), pas les volumes.
- **TCGA :** les tables brutes d'expression/mutations/CNA ne sont pas présentes dans le dépôt. Les dossiers `models/exported/tcga` et `C:\Users\dell\Downloads\BrainTumor_TCGA` contiennent des modèles, encodeurs et contrats de features, pas le cohort brut. Les notebooks montrent des chemins Kaggle/Google Drive distants.
- **Fusion :** deux expériences partielles existent : CNN IRM 2D + métadonnées cliniques/clusters présentes dans le `data.csv` LGG, et CNN IRM 3D + variables cliniques/MGMT au sein de la cohorte UCSF. Elles ne constituent pas une fusion vérifiée des trois datasets. L'expérience 2D n'a pas chargé les tables du dataset biomarkers pendant son exécution (`Fichiers biomarkers : 0` dans la sortie sauvegardée). La démonstration 3D/TCGA contient un score TCGA codé en dur (`pA = 0.82`) et ne relie pas un patient TCGA à un patient UCSF.
- **Patients communs vérifiables :** les 109 identifiants TCGA de l'export 2D et les 495 identifiants UCSF-PDGM de l'export 3D n'ont aucun recouvrement exact (`0`). Les identifiants bruts de la cohorte TCGA d'entraînement ne sont pas exportés dans le dépôt; un recouvrement biologique inter-cohorte ne peut donc pas être calculé.
- **Streamlit :** le Dashboard scanne uniquement `data/raw`, donc il ne détecte pas les datasets LGG/UCSF/TCGA actuellement absents du dépôt. La page « Analyser » permet l'upload d'un CSV TCGA, mais désactive IRM 2D, IRM 3D et fusion multimodale. Le CSV uploadé est distinct du dataset local d'entraînement.

**Verdict :** données brutes partiellement présentes hors dépôt; artefacts et tables dérivées regroupés dans `models/`; fusion partielle expérimentale confirmée; **fusion patient-level des trois modalités non confirmée**.

## 1. État des datasets

| Dataset | Données brutes dans le checkout ? | Chemins exacts identifiés | Patients / volumes / fichiers vérifiables | Formats et état |
|---|---|---|---|---|
| IRM 2D — LGG MRI Segmentation | **Non** | Source d'entraînement Kaggle : `/kaggle/input/datasets/mateuszbuda/lgg-mri-segmentation/kaggle_3m`. Copies locales : `C:\Users\dell\Downloads\archive (1)\lgg-mri-segmentation\kaggle_3m` et `C:\Users\dell\Downloads\archive (1)\kaggle_3m`. | Par copie : 110 dossiers/IDs patients, 3 929 images, 3 929 masques; `data.csv` : 110 lignes, dont 109 avec grade connu. | TIFF RGB 256×256; masques TIFF 8 bits mono, valeurs 0/255; 3 929/3 929 paires exactes. Deux copies locales identiques. |
| IRM 3D — UCSF-PDGM | **Non** | Motif du notebook : `/kaggle/input/**/UCSF-PDGM-*_nifti`; métadonnées : `/kaggle/input/**/UCSF-PDGM-metadata_v5.csv`. Aucun chemin Windows ou slug Kaggle concret conservé. | Sortie notebook : 495 patients baseline, 495 avec images. Dans les exports du dépôt : 495 lignes de labels, 495 de features, 495 de probabilités CNN et 495 de splits. | Les entrées source sont des volumes NIfTI; les fichiers d'image source ne sont pas locaux. Les exports du dépôt sont CSV et checkpoints, non les volumes. |
| TCGA multi-omics — biomarkers | **Non** | Chemin du notebook d'entraînement : `/kaggle/input/datasets/islameouh/biomarkers`. Exports de modèles locaux : `C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\models\exported\tcga` et copie `C:\Users\dell\Downloads\BrainTumor_TCGA`. | Sorties du notebook : patients `(1122, 9)`, échantillons `(1122, 48)`, mutations `(30729, 237)`, CNA `(24775, 1086)`. Cohortes avec labels : IDH 794, MGMT 745, GRADE 730. Ces lignes ne sont pas à assimiler à des patients uniques entre tables. | Tables texte/TSV dans la source distante; joblib, encodeurs et JSON dans le dépôt. Les tables brutes ne sont pas dans le dépôt. |

### 1.1 IRM 2D — audit des fichiers LGG

**Chemin principal vérifié :**

```text
C:\Users\dell\Downloads\archive (1)\lgg-mri-segmentation\kaggle_3m
```

**Copie supplémentaire vérifiée :**

```text
C:\Users\dell\Downloads\archive (1)\kaggle_3m
```

Les deux copies ont 7 860 fichiers chacune. Tous les chemins relatifs ont la même taille et le même SHA-256 entre les deux copies; il s'agit d'une duplication du même dataset, pas de deux cohortes indépendantes.

| Vérification sur une copie | Résultat |
|---|---:|
| Fichiers totaux | 7 860 |
| Dossiers patients | 110 |
| Images MRI TIFF | 3 929 |
| Masques TIFF | 3 929 |
| Images sans masque par basename/dossier | 0 |
| Masques sans image correspondante | 0 |
| Paires de dimensions différentes | 0 |
| Fichiers illisibles pendant l'inspection | 0 |
| Images dupliquées par SHA-256 dans la copie | 0 |
| Groupes de masques identiques | 1 groupe de 2 556 |
| Masques vides | 2 556 |
| Masques avec pixels de tumeur | 1 373 |

Toutes les images mesurées sont des TIFF `RGB`, `256×256`; tous les masques sont des TIFF `L` (niveaux de gris), `256×256`, valeurs observées `{0, 255}`. Aucune autre classe de masque n'a été observée. Le groupe de 2 556 masques identiques correspond aux masques vides entièrement noirs; les contenus de masques positifs sont distincts par SHA-256.

`data.csv` contient 110 lignes et 18 champs, notamment le patient TCGA, le grade, l'âge, le genre et les variables de clusters `RNASeqCluster`, `MethylationCluster`, `miRNACluster`, `CNCluster`, `RPPACluster`, `OncosignCluster` et `COCCluster`. Les grades disponibles sont `1: 51`, `2: 58`, plus une ligne sans grade. Le notebook mappe ces grades comme `G2`/`G3`; le dataset n'étiquette donc pas ces images comme présence/absence de tumeur de manière indépendante des masques.

La sortie de `photo2dnew.ipynb` rapporte 7 858 images et 7 858 masques à partir d'un glob récursif Kaggle qui trouve deux chemins `data.csv`; ce compte double les copies visibles dans cet environnement. Dans la cellule suivante, le chemin explicite `ROOT` ne retient que 3 841 coupes correspondant aux 109 patients avec grade, puis 1 348 coupes positives selon les masques. Le décompte local d'une seule copie est 3 929 images/masques.

### 1.2 IRM 3D — artefacts présents, données brutes absentes

Le notebook `irm-celebrales.ipynb` déclare 495 dossiers UCSF-PDGM baseline et 495/495 patients avec images. Il prétraite les modalités T1c et FLAIR avec les masques, puis produit une entrée 2 canaux `96×96×96`.

Les artefacts locaux associés sont sous :

```text
C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\models\exported\irm
C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\models\checkpoints\irm_3d
```

Fichiers dérivés présents dans `models/exported/irm` :

- `labels_clean.csv` : 495 lignes, 8 colonnes (`ID`, `pid`, âge, sexe, MGMT, cible IDH, grade, disponibilité image).
- `features_irm.csv` : 495 lignes, 26 colonnes, avec mesures de régions NCR/ED/ET/WT/TC et intensités T1c/FLAIR.
- `cnn_probs.csv` : 495 lignes, `pid`, fold, score CNN.
- `splits.csv` : 495 lignes, `pid`, fold.
- `results_ml.csv`, `results_final.csv`, `fusion_config.json`, `fusion_lr.joblib`.
- Cinq checkpoints `idh_cnn_fold0.pt` à `idh_cnn_fold4.pt`.

Le notebook indique aussi des fichiers intermédiaires `irm/{pid}_x.npy` et `irm/{pid}_seg.npy` sous `/kaggle/working/irm`. Ils ne sont pas présents dans le checkout ni dans l'export `BrainTumor_IRM` inspecté. Les tables et checkpoints ne permettent pas de reconstruire les volumes MRI sources.

### 1.3 TCGA — exports de modèles présents, données brutes absentes

Le notebook d'entraînement des biomarqueurs lit sous `/kaggle/input/datasets/islameouh/biomarkers` les tables cliniques patient/échantillon, mutations et CNA. Ces sources n'ont pas été retrouvées dans `data/raw`, `data/processed`, ou `models/` du checkout.

Les seuls artefacts TCGA locaux du checkout sont sous `models/exported/tcga` : trois estimateurs IDH/MGMT/GRADE, leurs encodeurs, `selected_features.json`, `metadata.json`, `final_metrics.json`, `custom_transformers.py` et `requirements_tcga.txt`. Les modèles reçoivent, via leur préprocesseur d'entraînement, 34 306 colonnes brutes pour IDH ou 34 310 pour MGMT/GRADE et produisent un espace de 100 features sélectionnées. Ces exports ne contiennent pas le tableau patient-level brut.

Une autre lignée de notebooks TCGA (« Traitement génomique TCGA ») utilise Google Drive, notamment :

```text
/content/drive/MyDrive/BrainTumor_Project/genomics
/content/drive/MyDrive/BrainTumor_Project/genomics/raw/RNA_Seq
/content/drive/MyDrive/BrainTumor_Project/genomics/processed/RNA_Seq
/content/drive/MyDrive/BrainTumor_Project/genomics/metadata
```

Les sorties historiques font état d'un manifeste RNA-seq de 888 fichiers et du traitement de 888 TSV sans erreur dans une cellule. La construction de matrices `counts_matrix`/`tpm_matrix` apparaît dans le notebook, mais aucun chemin de persistance des matrices n'est établi dans les cellules inspectées. Les sorties d'une autre cellule comptent 1 779 TSV présents pour 888 attendus; une ancienne révision du notebook rapporte zéro TSV local. Ces sorties distantes incohérentes ne démontrent donc pas qu'un dataset de matrices TCGA complet est actuellement présent et directement utilisable.

## 2. Fusion des modalités et correspondances patients

### 2.1 Résultats de l'inspection des liens

| Vérification | Résultat fondé sur les preuves locales |
|---|---|
| Les trois jeux de données bruts sont présents ensemble dans le dépôt | **Non.** Le répertoire `data/raw` ne contient que `.gitkeep`; aucun jeu source complet n'est placé sous `data/`. |
| Les artefacts sont regroupés sous un même dossier | **Oui, les exports de modèles** sont organisés sous `models/checkpoints` et `models/exported`. Ce regroupement de fichiers n'est pas une fusion de cohortes. |
| IRM 2D + variables TCGA/cliniques | **Fusion partielle expérimentale confirmée.** Le notebook 2D agrège les scores CNN par patient et entraîne un classifieur de seconde étape sur `logit_cnn` + âge/genre + clusters inscrits dans le `data.csv` LGG. Les données raw du dataset biomarkers n'ont pas été chargées dans l'exécution (`Fichiers biomarkers : 0`). Il ne s'agit pas d'une fusion avec les sorties IDH/MGMT/GRADE du dataset TCGA multi-omics séparé. |
| IRM 3D + données cliniques/MGMT | **Fusion partielle confirmée dans la cohorte UCSF.** Le notebook joint `cnn_probs.csv`, `labels_clean.csv` et `features_irm.csv` par `pid` et entraîne un modèle clinique + logit CNN sur les sujets UCSF. |
| IRM 2D + IRM 3D | **Aucune jointure confirmée.** Les exports portent 109 IDs `TCGA-...` et 495 IDs `UCSF-PDGM-...`; l'intersection exacte des identifiants sauvegardés est 0. Aucun fichier de correspondance d'ID entre cohortes n'a été trouvé. |
| IRM 2D + cohorte TCGA raw | **Non confirmée comme fusion de deux datasets distincts.** Le notebook 2D essaie d'inspecter `clinical_patient` du dossier biomarkers, mais sa sortie enregistrée donne zéro fichier biomarkers. Les variables de clusters du `data.csv` LGG sont bien associées aux patients 2D, mais ce n'est pas une table de mesures brutes multi-omics issue des modèles TCGA. |
| IRM 3D + cohorte TCGA raw | **Non confirmée au niveau patient.** Le `fusion_config.json` 3D consigne une AUC de référence `auc_A_tcga`, mais le modèle joblib s'appuie sur les covariables cliniques/MGMT et le logit CNN UCSF. La démonstration de décision finale utilise `pA = 0.82` codé en dur, sans prédiction TCGA liée à l'ID UCSF affiché. |
| Fusion 2D + 3D + TCGA dans une table commune | **Non trouvée.** Aucun fichier, pipeline, schéma commun ou manifeste d'alignement ne relie les trois sources. |
| Nombre de patients disposant des trois modalités | **Inconnu / non vérifiable; aucun patient multimodal à trois sources n'est démontré.** |

### 2.2 Expérience de fusion IRM 2D

Le notebook `photo2dnew.ipynb` utilise le TCGA barcode pour rattacher les coupes, le label de grade et les métadonnées du `data.csv`. Le modèle de seconde étape sauvegardé (`fusion2d_lr.joblib`) reçoit 34 colonnes, dont `logit_cnn`, âge/genre et variables one-hot de clusters. `patients_oof.csv` contient 109 lignes, une par patient gradé, et les prédictions OOF.

Cette fusion est une expérience tardive image + covariables/cluster au niveau des patients LGG. Elle ne contient pas les matrices brutes RNA-seq/CNA/mutations du dataset biomarkers. La cellule d'exploration a recherché ces tables séparément, mais la sortie exécutée dit `Fichiers biomarkers : 0`; le test de recouvrement qui dépendait de `clinical_patient` n'a donc pas de résultat rapporté.

Les métriques sauvegardées sont des résultats historiques (CNN seul AUC globale `0,475`; modèle biomarqueurs/covariables seul `0,713`; fusion 2D + covariables `0,707`). Elles ne prouvent pas que le modèle soit connecté à Streamlit ni que la fusion soit validée sur une cohorte indépendante.

### 2.3 Expérience de fusion IRM 3D

Les tableaux `labels_clean`, `features_irm` et `cnn_probs` sont joints par le `pid` numérique UCSF; le classifieur de fusion reçoit âge, sexe, MGMT one-hot et `logit_cnn` (7 colonnes). La sortie sauvegardée indique 495 cas dans la cohorte et des résultats de test historiques. C'est une fusion patient-level des scores IRM et des covariables de la même cohorte UCSF, pas la fusion des 3 jeux bruts.

Le notebook définit en plus une fonction qui combine une probabilité TCGA `pA` et une probabilité UCSF `pB`, mais l'exemple de démonstration attribue manuellement `pA = 0.82`. Aucun patient TCGA correspondant n'est lié au patient UCSF 4. Ce calcul illustratif et les poids stockés dans `fusion_config.json` ne certifient pas une fusion cross-cohort patient-level.

### 2.4 Identifiants effectivement inspectés

- `models/exported/mri_2d/patients_oof.csv` : 109 IDs TCGA distincts.
- `models/exported/irm/labels_clean.csv` : 495 IDs `UCSF-PDGM-...` distincts.
- Recouvrement exact entre ces exports : **0**.
- La table du modèle TCGA ne fournit pas de patients dans le dépôt. Les données sources pour comparer leurs barcodes à ceux de LGG sont absentes; le nombre de correspondances entre cohortes n'est pas calculable à partir des fichiers conservés.

Un identifiant numérique `pid` dans UCSF et un barcode TCGA sont deux espaces d'identifiants différents. Aucune correspondance ne peut être supposée ou synthétisée.

## 3. Inventaire des notebooks

| Notebook et chemin absolu | Exécution enregistrée | Rôle, données et opérations | Artefacts / constat |
|---|---|---|---|
| `C:\Users\dell\Downloads\photo2dnew.ipynb` | 5 cellules code exécutées | LGG TIFF; `data.csv`; recherche d'un dataset biomarkers TCGA distant; sélection des coupes tumorales par masque; ResNet-18 et fusion CNN + âge/genre/clusters. | Écrit historiquement `patients_lgg.csv`, `slices_lgg.csv`, cinq `grade_cnn2d_fold*.pt`, `fusion2d_lr.joblib`, `fusion2d_config.json`, `results_2d.csv`, `patients_oof.csv`. Les checkpoints/config/résultats sont présents dans `models/`. La sortie indique `Fichiers biomarkers : 0`. |
| `C:\Users\dell\Downloads\photo2d.ipynb` | 1 cellule code exécutée | Ancienne exploration des fichiers TIFF/masques et identifiants TCGA. | Pas de preuve d'un export d'entraînement ou d'un modèle de segmentation dans la cellule unique. |
| `C:\Users\dell\Downloads\photo2d (1).ipynb` | 1 cellule code exécutée | Variante d'exploration 2D des TIFF/masques et barcodes. | Pas de preuve d'un pipeline complet de fusion ou segmentation. |
| `C:\Users\dell\Downloads\irm-celebrales.ipynb` | 7 cellules code exécutées | UCSF-PDGM NIfTI; sélection baseline, T1c/FLAIR et masques; crop et features IRM; merges par `pid`; CNN 3D IDH et fusion clinique + CNN. | Exporte folds CNN, `labels_clean.csv`, `features_irm.csv`, `cnn_probs.csv`, `splits.csv`, résultats, `fusion_lr.joblib`, `fusion_config.json` et `BrainTumor_IRM.zip`. Les tableaux et checkpoints sont présents dans `models/exported/irm`. Les volumes `.npy` et NIfTI ne sont pas dans le dépôt. |
| `C:\Users\dell\Downloads\braintumor-ai-biomarkers.ipynb` | 69 cellules code exécutées sur 70 | Tables biomarkers TCGA sous `/kaggle/input/datasets/islameouh/biomarkers`; modèles distincts IDH/MGMT/GRADE; splits/train/test et sélection de features. | Exporte les trois modèles/encodeurs, `selected_features.json`, `metadata.json`, métriques et dépendances dans `/kaggle/working/BrainTumor_AI` et ZIP. Les exports joblib/JSON sont sous `models/exported/tcga`; les tables brutes ne sont pas présentes. |
| `C:\Users\dell\Downloads\Traitement_génomique_TCGA.ipynb` | 8 cellules code exécutées sur 9 | Création d'un manifeste RNA-seq sous Google Drive et lecture d'échantillons; la sortie d'une cellule ne trouve aucun TSV dans un dossier brut local du runtime. | Chemins inscrits sous `/content/drive/MyDrive/BrainTumor_Project/genomics`; aucune table source ou matrice sauvegardée retrouvée dans le dépôt. |
| `C:\Users\dell\Downloads\Traitement_génomique_TCGA (1).ipynb` | 50 cellules code exécutées sur 51 | Téléchargement/inspection de 888 fichiers RNA-seq TSV depuis GDC, preprocessing des counts/TPM, construction en mémoire des matrices. | L'exécution rapporte 888 fichiers traités sans erreur, mais une validation ultérieure compte 1 779 fichiers pour 888 attendus. Les cellules inspectées construisent les matrices mais ne montrent pas de persistance des matrices dans un chemin local vérifiable. |
| `C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\BrainTumor_Ai_pynb.ipynb` | 104 cellules exécutées sur 110 | Notebook exploratoire BraTS2023-GLI, volumes NIfTI et masques; construit un manifeste et des features MRI, puis joint manifest/features par `patient_id`. Ce n'est pas UCSF-PDGM, LGG 2D ou la cohorte biomarkers TCGA. | Chemins de sortie inscrits dans `/content/drive/MyDrive/BrainTumor-AI/...`, dont `data/processed/brats2023_mri_final.csv`; ce CSV de sortie n'est pas présent dans le checkout actuel. |
| `C:\Users\dell\Downloads\BrainTumor_Ai_pynb (1).ipynb`, `C:\Users\dell\Downloads\BrainTumor_Ai_pynb (2).ipynb` | 0 cellule exécutée chacune | Variantes BraTS contenant du code de merge par `patient_id`. | Aucun résultat d'exécution ou export établi par ces copies. |
| `C:\Users\dell\Downloads\BrainTumor_AI_Kaggle.ipynb` | 0 cellule exécutée | Adaptation Kaggle non exécutée pour explorer et prétraiter BraTS2023-GLI. Le notebook attend un dataset externe Hugging Face/Kaggle de 1 251 patients; ce n'est pas l'un des trois datasets ciblés. | Aucun résultat d'exécution ni fichier généré confirmé. |

Les deux ensembles de notebooks de segmentation U-Net ci-dessous sont présents dans le dépôt mais leurs cellules n'ont pas été exécutées (`execution_count` nul pour toutes les cellules code) :

- `notebooks/01_dataset_exploration.ipynb`
- `notebooks/02_preprocessing.ipynb`
- `notebooks/03_train_unet2d_colab.ipynb`
- `notebooks/04_train_unet3d_colab.ipynb`
- `notebooks/colab/00_environment_setup.ipynb`
- `notebooks/colab/01_remote_dataset_access.ipynb`
- `notebooks/colab/02_remote_preprocessing.ipynb`
- `notebooks/colab/02_train_unet2d.ipynb`
- `notebooks/colab/03_train_unet3d.ipynb`
- `notebooks/colab/04_train_nnunet.ipynb`
- `notebooks/colab/05_evaluate_models.ipynb`
- `notebooks/colab/06_export_models.ipynb`

Ils décrivent une trame de préparation, entraînement, évaluation/export U-Net/nnU-Net et un accès distant, mais pas un run effectué ni un checkpoint sauvegardé. L'inventaire des poids dans `models/checkpoints` et `models/exported` retrouve des folds de classification 2D/3D et des estimateurs tabulaires; aucun poids de segmentation U-Net/nnU-Net n'a été retrouvé. Aucun notebook inspecté ne prouve l'entraînement d'une segmentation sur LGG.

## 4. Arborescence pertinente réellement présente

Arborescence réduite aux dossiers et fichiers utiles à cet audit; les autres fichiers d'application, dépendances et assets sans rapport direct ne sont pas développés :

```text
BrainTumor-main/
├── app/
│   ├── streamlit_app.py
│   └── dashboard_components.py
├── data/
│   ├── brain_council.sqlite3
│   ├── raw/
│   │   └── .gitkeep
│   ├── processed/
│   │   └── .gitkeep
│   └── splits/
│       └── .gitkeep
├── models/
│   ├── checkpoints/
│   │   ├── irm_2d/             # folds grade CNN, fusion2d joblib/config, résultats
│   │   └── irm_3d/             # folds IDH CNN, fusion joblib/config, résultats
│   └── exported/
│       ├── irm/                # labels/features/probas/splits CSV + folds 3D
│       ├── mri_2d/             # patients_oof.csv + folds/fusion 2D
│       └── tcga/               # trois modèles/encodeurs, selected_features, métadonnées
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_train_unet2d_colab.ipynb
│   ├── 04_train_unet3d_colab.ipynb
│   └── colab/                  # setup, accès distant, train/eval/export (non exécutés)
├── reports/
│   └── audits/
│       ├── dataset_and_training_recovery_report.md
│       └── multimodal_fusion_audit.md
└── src/brain_tumor_ai/services/
    ├── dataset_statistics.py
    └── models.py
```

`data/brain_council.sqlite3` est la base de l'application; son schéma contient les tables applicatives `patients` et `examinations`, mais aucun manifeste de jointure entre cohortes MRI/TCGA. Les données LGG se trouvent hors checkout dans Downloads. Les volumes UCSF et tables TCGA bruts ne sont pas présents dans l'arborescence du projet.

### Candidat différent trouvé dans la copie Documents

La copie distincte `C:\Users\dell\Documents\BrainTumor-AI\BrainTumor-AI\data\raw\BraTS-GLI-fastlane` contient 26 fichiers (20 modalités MRI NIfTI, 5 masques, un YAML) pour 5 sessions et 3 préfixes de sujet. Elle est différente des trois datasets ci-dessus, ne prouve pas l'entraînement des modèles LGG/UCSF/TCGA et n'est pas dans le checkout Downloads audité.

## 5. Connexion à Streamlit

### Dashboard

- `app/streamlit_app.py` obtient des métriques d'activité utilisateur depuis SQLite et un inventaire de modèles depuis leurs dossiers.
- `app/dashboard_components.py` appelle `collect_dataset_statistics()` pour afficher les datasets bruts.
- `src/brain_tumor_ai/services/dataset_statistics.py` parcourt exclusivement `<project_root>/data/raw`; son code exclut explicitement `models/` (checkpoints, OOF, CSV de features/résultats) afin de ne pas confondre sorties de modèles et datasets sources.
- Comme `data/raw` ne contient que `.gitkeep`, cette section Dashboard n'a pas accès aux trois datasets sources présents dans les chemins Kaggle/Downloads.

### Page « Analyser »

- La branche TCGA permet à l'utilisateur d'envoyer un CSV et le lit avec `pandas.read_csv`; ce n'est pas un chargement automatique de la cohorte locale d'entraînement.
- Le code appelle `tcga_predict()` à partir du CSV uploadé. Le service charge les artefacts `models/exported/tcga`; il n'ouvre pas les tables raw TCGA d'entraînement.
- Le contrat demandé par la page présente les 100 features sélectionnées; le pipeline exporté inclut toutefois un `OmicsPreprocessor` dont l'entrée attend 34 306 ou 34 310 colonnes brutes. Le service sélectionne 100 colonnes avant de transmettre les données au pipeline; le contrat doit être corrigé/testé avant de considérer l'inférence TCGA comme fonctionnelle.
- IRM 2D et IRM 3D sont explicitement désactivées et ne chargent pas leurs checkpoints sur la page.
- La fusion multimodale est explicitement désactivée; l'interface indique l'absence de manifeste patient commun/pipeline reproductible.

**État de préparation Streamlit :** les trois cohortes brutes ne sont pas prêtes à être branchées directement. Des exports de modèles/résultats existent. La page d'upload TCGA est une entrée utilisateur distincte, tandis que les deux modes IRM et la fusion centrale n'ont pas d'inférence intégrée.

## 6. Verdict final

| Verdict demandé | Conclusion justifiée |
|---|---|
| DATASETS PRÉSENTS ET IDENTIFIÉS | **Partiellement.** Le LGG est identifié et présent en deux copies identiques hors du projet; les exports dérivés des deux autres cohortes sont dans le projet. |
| DATASETS PARTIELLEMENT PRÉSENTS | **Oui.** Les données brutes ne sont pas regroupées dans le checkout; il contient seulement des artefacts et tables dérivées pour UCSF/TCGA. |
| DATASETS MANQUANTS | **Oui dans le dépôt :** NIfTI UCSF-PDGM bruts et tables raw TCGA manquants; LGG raw également absent du dépôt, mais retrouvé localement dans Downloads. |
| DATASETS SIMPLEMENT REGROUPÉS | **Les exports uniquement.** Les modèles, résultats et tableaux dérivés sont regroupés sous `models/`; cela ne fusionne pas les cohortes. |
| FUSION PARTIELLE | **Oui, dans des expériences distinctes :** MRI 2D + covariables/cluster LGG; MRI 3D + clinique/MGMT UCSF. Aucun alignement inter-cohorte TCGA–UCSF n'est établi. |
| FUSION DES TROIS MODALITÉS CONFIRMÉE | **Non.** Aucun tableau ou modèle commun par patient des trois sources n'a été trouvé; l'exemple de probabilité TCGA dans le notebook 3D est codé en dur. |
| FUSION NON CONFIRMÉE | **Oui pour la fusion 2D + 3D + dataset TCGA brut.** La fusion centrale à trois modalités n'est pas confirmée et n'est pas intégrée à Streamlit. |

### Prochaine étape d'intégration recommandée

1. Décider si le projet doit embarquer LGG ou seulement le télécharger/l'indexer depuis son chemin externe; conserver un chemin source explicite et un manifeste patient/paire.
2. Récupérer les volumes et métadonnées UCSF-PDGM d'origine, puis les données TCGA brutes exactes utilisées pour entraîner les exports.
3. Créer un manifeste patient commun uniquement si des identifiants sources documentés permettent le rapprochement. Ne pas traiter les IDs UCSF et TCGA comme équivalents.
4. Pour une fusion multimodale, spécifier et tester le schéma patient-level, les règles de modalités manquantes, les splits indépendants et les origines de chaque feature avant l'entraînement d'un modèle commun.
5. Corriger le contrat d'entrée TCGA et tester l'intégration sur des fixtures non sensibles; intégrer MRI seulement après validation séparée de ses architectures, preprocessing et entrées.
6. Garder IRM 2D, IRM 3D et fusion multimodale désactivées tant qu'un pipeline reproductible, patient-associé et validé sur données indépendantes n'est pas disponible.

Cet audit est en lecture seule vis-à-vis des datasets, notebooks, checkpoints et pages Streamlit. Il n'a exécuté aucun notebook, entraînement, merge ou prédicteur.
