# Rapport de récupération des datasets et des entraînements

## Synthèse

Trois ensembles de données sont reliés à des entraînements exécutés et à des artefacts retrouvés dans les notebooks et les dossiers d'export :

1. **LGG MRI Segmentation** : dataset local complet, utilisé par un classifieur 2D ResNet-18 pour distinguer les grades G2 et G3 sur des coupes déjà sélectionnées à l'aide des masques.
2. **UCSF-PDGM** : dataset utilisé par un classifieur 3D d'IDH. Le dataset brut n'a pas été retrouvé sur cet ordinateur; son emplacement d'entraînement apparaît sous forme de glob Kaggle dans le notebook.
3. **TCGA multi-omics / biomarkers** : données génomiques utilisées pour entraîner trois estimateurs (IDH, MGMT et grade). Les tables brutes ne sont pas présentes dans les copies locales retrouvées; le notebook enregistre le chemin Kaggle.

Le classifieur 2D est le premier pipeline que l'on peut restaurer pour un **test contrôlé sur son domaine d'entraînement** : les cinq checkpoints se chargent strictement et une vérification sur un patient tenu à l'écart reproduit l'agrégat OOF sauvegardé à `1e-8` près. Ce n'est toutefois ni un détecteur de tumeur ni un classifieur prêt pour des coupes arbitraires : il classe G2 contre G3 et l'entraînement sélectionne les coupes positives avec des masques. Son AUC CNN enregistrée est proche du hasard (AUC globale `0,475`). Il ne doit pas être activé comme prédiction clinique.

Le classifieur 3D est reconstructible à partir du notebook, mais son dataset volumique est absent localement et son preprocessing exige un masque de segmentation. Aucun checkpoint de segmentation n'a été trouvé. Le modèle ne peut donc pas encore analyser un nouveau volume sans d'abord restaurer le jeu de données et le workflow masque.

**Aucune segmentation tumorale entraînée et exploitable n'a été retrouvée.** Les U-Net du projet sont des définitions/configurations sans poids entraînés. Les résultats historiques ci-dessous sont des valeurs consignées par les notebooks/CSV, non une validation clinique ou une reproduction indépendante.

## Périmètre et méthode

La recherche a couvert le projet et ses parents visibles, `C:\Users\dell\Downloads`, `C:\Users\dell\Documents`, `C:\Users\dell\Desktop`, ainsi que les dossiers de projets non masqués du profil utilisateur. Le seul volume local détecté était `C:`. Les notebooks exécutés, leurs sorties, manifests, CSV de métriques, fichiers de poids et copies locales ont été comparés. Les copies de checkpoints ont été comparées par SHA-256; les fichiers LGG en double ont été comparés par chemin relatif, taille et SHA-256.

Onze anciens noms de dossiers de compatibilité Windows sous le profil ne résolvent pas vers des dossiers présents : `Application Data`, `Cookies`, `IntelGraphicsProfiles`, `Local Settings`, `Menu Démarrer`, `Mes documents`, `Modèles`, `Recent`, `SendTo`, `Voisinage d'impression` et `Voisinage réseau`. Ils n'ont fourni aucune donnée. Les dossiers masqués et système (notamment `AppData`) et l'intégralité des répertoires système de `C:` n'ont pas été parcourus; aucun autre volume n'était disponible. L'absence d'un fichier dans les emplacements sondés ne prouve donc pas son absence de tout support externe ou emplacement non parcouru.

Les tests ont utilisé des environnements Python 3.12.10 distincts. Aucun checkpoint ni dataset n'a été modifié, déplacé ou écrasé. Aucun réentraînement, prédiction TCGA, prédiction sur une nouvelle image médicale, ni test de segmentation n'a été exécuté.

## 1. Les trois datasets reliés à un entraînement

### 1.1 LGG MRI Segmentation — classifieur IRM 2D

**Nom/source enregistré :** LGG MRI Segmentation, Kaggle dataset de `mateuszbuda`.

**Chemin d'entraînement enregistré dans le notebook :**

```text
/kaggle/input/datasets/mateuszbuda/lgg-mri-segmentation/kaggle_3m
```

**Copies locales retrouvées :**

```text
C:\Users\dell\Downloads\archive (1)\lgg-mri-segmentation\kaggle_3m
C:\Users\dell\Downloads\archive (1)\kaggle_3m
```

Les deux copies comprennent chacune 7 860 fichiers : 110 dossiers patients, 3 929 images TIFF, 3 929 masques TIFF, ainsi que les fichiers de métadonnées. Les 7 860 fichiers des deux copies ont des chemins relatifs correspondants, les mêmes tailles et les mêmes SHA-256. Il s'agit donc de deux copies identiques de ce dataset, pas de deux cohortes distinctes.

Le `data.csv` contient 110 patients; 109 ont un grade utilisable (G2 : 51; G3 : 58; un grade manquant). Le notebook a retenu 1 348 coupes positives issues de 109 patients pour l'entraînement. La présence de masques est établie par les fichiers TIFF `*_mask.tif`. Le notebook utilise ces masques pour sélectionner les coupes contenant une tumeur; ils ne constituent pas des sorties du classifieur.

| Élément | Contrat de l'entraînement 2D |
|---|---|
| Tâche | Classification du grade G2 contre G3; ce n'est pas la détection « tumeur / pas de tumeur ». |
| Architecture | `torchvision.models.resnet18(weights=None)` avec couche finale à une sortie scalaire (logit). Tous les cinq state_dicts ont été chargés strictement dans la reconstruction correspondant au notebook. |
| Entrée | Coupes TIFF RGB, source 256×256, redimensionnées en 224×224; trois canaux. |
| Prétraitement | Conversion en tenseur, échelle `/255`, normalisation ImageNet; flips et jitter d'intensité à l'entraînement. |
| Étiquettes | `grade = (neoplasm_histologic_grade == 2)`: `0 = G2`, `1 = G3`. La configuration confirme `grade_1_is: G3`. |
| Sélection des coupes | Coupes positives sélectionnées à partir du masque de référence. Cette information n'existe pas pour une image d'upload non annotée. |
| Entraînement | BCE-with-logits, AdamW (`lr=3e-4`, `weight_decay=1e-4`), 10 epochs, batch 32, cinq folds groupés par patient. |
| Mesures sauvegardées | CNN seul : AUC CV moyenne `0,476 ± 0,054`, AUC globale `0,475`. Ce résultat expérimental est faible et non clinique. |

**Interprétation :** les poids et le protocole sont restaurables pour reproduire/tester la classification de grades sur des coupes positives compatibles. Ils ne permettent pas de classifier toute image IRM sans politique de sélection de coupe indépendante des masques.

### 1.2 UCSF-PDGM — classifieur IRM 3D d'IDH

**Nom/source :** UCSF-PDGM, métadonnées v5, dataset NIfTI.

Le notebook `irm-celebrales.ipynb` recherche les entrées avec les motifs suivants :

```text
/kaggle/input/**/UCSF-PDGM-*_nifti
/kaggle/input/**/UCSF-PDGM-metadata_v5.csv
```

Le propriétaire/slug Kaggle et le chemin absolu concret du dossier de volumes ne sont pas conservés par le notebook. Aucun volume UCSF-PDGM, `UCSF-PDGM-metadata_v5.csv` ou `data_clinical_patient.txt` correspondant n'a été retrouvé dans les dossiers locaux examinés. Le seul chemin absolu récupérable est donc le glob de l'environnement Kaggle ci-dessus, pas un chemin local Windows.

Le notebook rapporte 495 patients de base avec images; les suivis `_FU` sont exclus. Les entrées configurées sont T1c et FLAIR, deux modalités. Le notebook construit la cible `IDH_mut` à partir du champ IDH : `1 = IDH muté`, `0 = IDH sauvage`.

| Élément | Contrat de l'entraînement 3D |
|---|---|
| Tâche | Classification binaire IDH muté / IDH sauvage. |
| Architecture | CNN 3D du notebook : quatre blocs Conv3d/BatchNorm/ReLU/MaxPool, canaux `2→16→32→64→128`, adaptive pooling, dense `128→64`, ReLU, dropout `0,3`, tête scalaire. |
| Entrée | Deux canaux T1c/FLAIR; volume recadré/rééchantillonné à `96×96×96`. |
| Prétraitement | Boîte englobante calculée depuis le masque de tumeur, marge 8 voxels; z-score sur voxels non nuls par modalité; interpolation linéaire MRI et plus proche voisin pour masque. |
| Entraînement | BCE-with-logits pondérée, AdamW (`lr=1e-3`, `weight_decay=1e-4`), batch 8, maximum 30 epochs, arrêt anticipé patience 8, flips/bruit aléatoires; test stratifié 20 %, puis cinq folds sur la partie entraînement, seed 42. |
| Résultats sauvegardés | CNN seul : AUC test `0,915`, IC95 `0,806–0,984`, F1 `0,849`; dans `results_final.csv`. Résultat historique, non reproduit dans cet audit. |

Le chemin du masque fait partie du preprocessing du classifieur. Aucun modèle de segmentation entraîné n'a été retrouvé pour générer ce masque à partir d'un nouveau volume. Les informations spatiales NIfTI doivent aussi être respectées lors d'une éventuelle reprise.

### 1.3 TCGA multi-omics / biomarkers — modèles génomiques

**Chemin d'entraînement enregistré :**

```text
/kaggle/input/datasets/islameouh/biomarkers
```

Ce chemin existe dans le contexte Kaggle du notebook, pas sur l'ordinateur audité. Les tables brutes ne sont pas incluses dans `C:\Users\dell\Downloads\BrainTumor_TCGA`; ce dossier contient les modèles et fichiers de configuration/export.

Les sorties exécutées du notebook donnent les tables : patients `(1122, 9)`, échantillons `(1122, 48)`, mutations `(30729, 237)` et CNA `(24775, 1086)`. Ces nombres sont des lignes/colonnes de tables, pas nécessairement des patients indépendants. Les cohortes étiquetées utilisées sont :

| Cible | Total étiqueté | Train | Test | Classes |
|---|---:|---:|---:|---|
| IDH | 794 | 635 | 159 | Mutant / WT |
| MGMT | 745 | 596 | 149 | Methylated / Unmethylated |
| GRADE | 730 | 584 | 146 | G2 / G3 / G4 |

Le notebook a entraîné LogisticRegression pour IDH et MGMT, RandomForest pour le grade; le `OmicsPreprocessor` effectue déduplication, imputation médiane, suppression de variables constantes et sélection supervisée de 100 variables. AUC de test enregistrées : IDH `0,9476`, MGMT `0,8356`, GRADE `0,7681`. Ces scores historiques ne sont pas recalculés ici.

Les exports contiennent toujours la préprocesseuse ajustée sur les schémas bruts de 34 306 variables (IDH) et 34 310 (MGMT/GRADE), puis un scaler/estimateur recevant 100 variables. `selected_features.json` liste ces 100 variables sélectionnées. Le service actuel `tcga_predict()` extrait uniquement ces 100 colonnes avant de transmettre le DataFrame au pipeline complet; le premier transformeur attend le schéma brut de 34k variables. Cette incompatibilité de contrat doit être corrigée avant toute prédiction réelle. Les noms/features d'entrée bruts sont encore présents dans l'attribut `feature_names_in_` de la préprocesseuse sérialisée.

## 2. Notebooks et traces d'entraînement retrouvés

| Notebook exécuté | Chemin absolu | Preuve/portée |
|---|---|---|
| `photo2dnew.ipynb` | `C:\Users\dell\Downloads\photo2dnew.ipynb` | Cellules exécutées pour préparation labels/données et CNN/folds; cellules 1–2 portent la cible grade, sauvegarde des cinq `grade_cnn2d_fold*.pt` et copie des poids. Dataset LGG. |
| `irm-celebrales.ipynb` | `C:\Users\dell\Downloads\irm-celebrales.ipynb` | Cellules exécutées de labels, preprocessing volumique, CNN/folds et export; sauvegarde de `idh_cnn_fold*.pt`, des labels, features et résultats. Dataset UCSF-PDGM. |
| `braintumor-ai-biomarkers.ipynb` | `C:\Users\dell\Downloads\braintumor-ai-biomarkers.ipynb` | Cellule 3 définit le chemin Kaggle; cellule 18 crée les splits, cellules 33–34 entraînent/exportent les modèles finaux. Dataset TCGA multi-omics. |

Les notebooks U-Net présents dans le projet et les configurations associées sont des bases de code/configuration, et non des preuves d'un entraînement achevé ou d'un checkpoint sauvegardé. Aucun checkpoint de segmentation n'a été trouvé.

## 3. Inventaire des checkpoints IRM et identité des copies

Chaque checkpoint indiqué ci-dessous existe sous le dossier externe d'export et dans `models\checkpoints`. La copie correspondante du dossier `models\checkpoints` est identique octet pour octet à l'export externe. Les copies projet sous `models\exported` ont également été constatées identiques lors de l'audit de compatibilité précédent. Les chemins de dossier sont donnés une fois par famille pour éviter toute ambiguïté.

**Préfixes absolus des checkpoints projet :**

```text
2D: C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\models\checkpoints\irm_2d
    C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\models\exported\mri_2d
3D: C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\models\checkpoints\irm_3d
    C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\models\exported\irm
```

| Modèle | Chemin source externe | Taille | Paramètres entraînables | SHA-256 |
|---|---|---:|---:|---|
| 2D fold 0 `grade_cnn2d_fold0.pt` | `C:\Users\dell\Downloads\BrainTumor_2D\grade_cnn2d_fold0.pt` | 44 788 619 | 11 177 025 | `e716550838564b9dd9c7686905d046d3717673b1d6e14c7cd322c1e089644258` |
| 2D fold 1 `grade_cnn2d_fold1.pt` | `C:\Users\dell\Downloads\BrainTumor_2D\grade_cnn2d_fold1.pt` | 44 788 619 | 11 177 025 | `ca638d4d38787ea340a2494c7852957ff1c761a63ce84383cba1cd8b03289fad` |
| 2D fold 2 `grade_cnn2d_fold2.pt` | `C:\Users\dell\Downloads\BrainTumor_2D\grade_cnn2d_fold2.pt` | 44 788 619 | 11 177 025 | `f7777c679ef412c29fa0e8ab0a754370aadd3a220d7ed46240880fc0f804a7bc` |
| 2D fold 3 `grade_cnn2d_fold3.pt` | `C:\Users\dell\Downloads\BrainTumor_2D\grade_cnn2d_fold3.pt` | 44 788 619 | 11 177 025 | `7f9df7bfd817c84992e61ced2b93b1966c9647d81365b3afcce2062246f81b3d` |
| 2D fold 4 `grade_cnn2d_fold4.pt` | `C:\Users\dell\Downloads\BrainTumor_2D\grade_cnn2d_fold4.pt` | 44 788 619 | 11 177 025 | `7e1db5d45f75291ecd26c65cbb4ea0d2f867e7d17c7ebf972d64891d1561e72c` |
| 3D fold 0 `idh_cnn_fold0.pt` | `C:\Users\dell\Downloads\BrainTumor_IRM\idh_cnn_fold0.pt` | 1 210 971 | 299 969 | `0cd4f2540d9ad1822cec4a2e0158099255fae5dbcc26d902058c996bf77dd78a` |
| 3D fold 1 `idh_cnn_fold1.pt` | `C:\Users\dell\Downloads\BrainTumor_IRM\idh_cnn_fold1.pt` | 1 210 971 | 299 969 | `884c9b8438a0194ca126fa156618ec1a98f67655948cf69a839d6a3fd5705e59` |
| 3D fold 2 `idh_cnn_fold2.pt` | `C:\Users\dell\Downloads\BrainTumor_IRM\idh_cnn_fold2.pt` | 1 210 971 | 299 969 | `a30ad07492d9c109c2716aa832846207c304dc88ad4782e9ff33bbf598be160a` |
| 3D fold 3 `idh_cnn_fold3.pt` | `C:\Users\dell\Downloads\BrainTumor_IRM\idh_cnn_fold3.pt` | 1 210 971 | 299 969 | `860eab54d88b2c82af599c3858e5b10c29b240900513b0aff3cabe71df61a30e` |
| 3D fold 4 `idh_cnn_fold4.pt` | `C:\Users\dell\Downloads\BrainTumor_IRM\idh_cnn_fold4.pt` | 1 210 971 | 299 969 | `b8c00a68ed5cde415b05bfada84ba9b4fe5ee78ec8397c1840aa6553187e027a` |

Les fichiers `.pt` sont des state_dicts bruts, pas des dictionnaires d'entraînement contenant optimiseur/epoch. Les comptes de paramètres ci-dessus excluent les buffers BatchNorm.

### Modèles sérialisés secondaires

Ces estimateurs existent dans les checkpoints projet et les exports. Ils ne sont pas des modèles d'image autonomes.

| Artefact | Taille | SHA-256 | Rôle/contrat |
|---|---:|---|---|
| `models\checkpoints\irm_2d\fusion2d_lr.joblib` | 3 809 | `b9b36af2999ac62516bf5ecae25a9990b4b7e81a33876b3196342f6a6d9680eb` | Imputer → scaler → LogisticRegression; 34 variables, dont logit CNN et variables cliniques/omics; mapping sémantique incomplet. |
| `models\checkpoints\irm_3d\fusion_lr.joblib` | 1 553 | `dc196bfef01084cea74a951d758b1f243ec64ba36e7b1315bc512e6e462dd088` | Scaler → LogisticRegression; 7 variables, dont logit CNN, âge/sexe/MGMT; pas un classifieur IRM autonome. |
| `models\exported\tcga\idh_model.joblib` | 2 457 761 | `a6fe83c236cf7c53a4f726e2016872b49182a03fd73a227d39e162cd7b1810ee` | LogisticRegression; classes encodées 0/1, étiquettes `Mutant`/`WT`; preprocessing ajusté sur 34 306 variables brutes puis sélection de 100. |
| `models\exported\tcga\mgmt_model.joblib` | 2 445 457 | `65252d5224dff31842fbf352d6a482bec1ac324bac1eee5a3d7df04898cd760b` | LogisticRegression; étiquettes `Methylated`/`Unmethylated`; 34 310 → 100 variables. |
| `models\exported\tcga\grade_model.joblib` | 2 862 922 | `4aaf3e7cc9e7e543c4b36cc61de43253d46e58bd8231f7ad75e8a1db4c8e97c0` | RandomForest; étiquettes `G2`/`G3`/`G4`; 34 310 → 100 variables. |

Les six fichiers `*_model.joblib` et `*_encoder.joblib` dans `C:\Users\dell\Downloads\BrainTumor_TCGA` ont des copies byte-identiques sous `models\exported\tcga`. Les encodeurs correspondants ont des tailles de 487 (IDH), 501 (MGMT) et 488 octets (GRADE). Les exports sont chargeables dans l'environnement `.venv_tcga` en enregistrant les classes personnalisées du notebook sous `__main__`; aucun `predict` n'a été exécuté.

## 4. Correspondance données → entraînement → artefacts

| Dataset | Notebook d'entraînement | Artefacts associés | Tâche | État de disponibilité |
|---|---|---|---|---|
| LGG MRI Segmentation | `C:\Users\dell\Downloads\photo2dnew.ipynb` | `C:\Users\dell\Downloads\BrainTumor_2D\grade_cnn2d_fold0.pt` … `grade_cnn2d_fold4.pt`; copies projet sous `models\checkpoints\irm_2d` et `models\exported\mri_2d` | IRM 2D, grade G2/G3 | Dataset local; pipeline de validation technique restauré, performances faibles et sélection de coupe dépendante des masques. |
| UCSF-PDGM | `C:\Users\dell\Downloads\irm-celebrales.ipynb` | `C:\Users\dell\Downloads\BrainTumor_IRM\idh_cnn_fold0.pt` … `idh_cnn_fold4.pt`; copies projet sous `models\checkpoints\irm_3d` et `models\exported\irm` | IRM 3D, IDH muté/sauvage | Notebook, checkpoint et protocole disponibles; données NIfTI absentes localement, masque requis. |
| TCGA biomarkers | `C:\Users\dell\Downloads\braintumor-ai-biomarkers.ipynb` | `C:\Users\dell\Downloads\BrainTumor_TCGA\{idh,mgmt,grade}_model.joblib`; copies projet sous `models\exported\tcga` | Génomique, IDH/MGMT/grade | Artefacts chargeables; tables brutes absentes localement; interface actuelle transmet le mauvais schéma de variables au pipeline. |

## 5. Candidat local non relié aux entraînements

Un petit ensemble BraTS-GLI fastlane a été trouvé dans :

```text
C:\Users\dell\Downloads\Dataset\BraTS-GLI-fastlane
C:\Users\dell\Documents\BrainTumor-AI\BrainTumor-AI\data\raw\BraTS-GLI-fastlane
```

Chaque copie contient 26 fichiers : 5 sessions, 3 préfixes de sujets, 20 fichiers de modalités NIfTI, 5 masques et un YAML. Il n'y a pas de preuve que ce dataset ait servi à entraîner l'un des checkpoints retrouvés; les notebooks BraTS liés sont exploratoires ou incomplets. Il n'est donc pas compté parmi les trois datasets d'entraînement.

## 6. Compatibilité et possibilité de récupération

| Modèle | Classement | Preuves et limites |
|---|---|---|
| Classifieur LGG 2D, cinq folds | **PRÊT POUR TEST D'INFÉRENCE — domaine restreint** | ResNet-18 et contrat récupérés dans le notebook; chargement strict des cinq folds; test contrôlé sur données de validation réussi. Ne pas appliquer à une image arbitraire sans retrouver une méthode de sélection de coupes sans masque. AUC globale sauvegardée `0,475`. |
| Classifieur UCSF 3D, cinq folds | **RÉCUPÉRABLE APRÈS CORRECTIONS** | Architecture exacte et preprocessing retrouvés; cinq state_dicts chargés strictement; smoke test synthétique de forme passé. Dataset réel local absent; le masque requis n'est pas produit par un modèle de segmentation disponible; aucune inférence sur volume médical n'a été faite. |
| Modèles TCGA IDH/MGMT/GRADE | **RÉCUPÉRABLES APRÈS CORRECTIONS** | Estimateurs et encodeurs chargés; versions TCGA du venv conformes aux pins. Le service sélectionne 100 colonnes avant le pipeline, alors que sa préprocesseuse attend les 34 306/34 310 colonnes brutes. Aucun CSV de prédiction n'a été exécuté. |
| Fusion 2D et fusion 3D | **RÉCUPÉRABLES UNIQUEMENT COMME FUSION** | Objets sérialisés; exigent leurs vecteurs d'entrée (logit CNN et variables cliniques/omics) et un mapping de classes complet. Ne remplacent pas un modèle IRM seul. |
| U-Net 2D / U-Net 3D du projet | **NON EXPLOITABLES ACTUELLEMENT** | Architectures/configurations uniquement; aucun poids entraîné ni évaluation de segmentation correspondant retrouvé. |
| BraTS-GLI local | **NON RELIÉ À UN MODÈLE** | Données locales partielles; aucun entraînement/checkpoint associé démontré. |

### Tests contrôlés déjà réalisés

- **2D :** les cinq checkpoints ont été strictement chargés avec l'architecture ResNet-18 reconstruite à partir du notebook. Sur un patient tenu à l'écart, les huit coupes tumorales positives ont donné des tenseurs de forme attendue et des probabilités finies dans `[0,1]`; leur agrégat moyen correspond au CSV OOF sauvegardé à `1e-8` près. Ce test vérifie la reproductibilité technique sur un exemple du protocole d'entraînement, pas la qualité clinique ou la généralisation.
- **3D :** les cinq checkpoints ont été strictement chargés dans le CNN défini par le notebook. Un test synthétique de forme `[1, 2, 16, 16, 16]` a produit un scalaire fini. Aucun volume NIfTI réel n'étant disponible localement, aucune inférence IRM 3D réelle n'a été exécutée.
- **TCGA :** modèles et encodeurs joblib inspectés/chargés; tailles du schéma brut et mappings d'étiquettes inspectés. Le statut de dépendances du projet retourne disponible dans `.venv_tcga`, mais l'incompatibilité de colonnes dans le chemin `tcga_predict()` reste bloquante. Aucune prédiction n'a été calculée.
- **Segmentation :** aucun test de modèle ou de masque n'est possible; aucun poids entraîné n'a été trouvé.

### Dépendances vérifiées

Environnement utilisé pour les tests CNN : Python `3.12.10`, PyTorch `2.16.0` CPU, SciPy `1.18.1`, NumPy `2.2.6`, pandas `2.3.3`, scikit-learn `1.10.0`. `torchvision`, `nibabel` et `xgboost` y sont absents. Le chargement 2D a été effectué avec une reconstruction `torch.nn` de l'architecture, sans `torchvision`; le test 3D synthétique ne nécessitait pas NIfTI.

L'environnement `.venv_tcga` passe la validation de dépendances inscrite dans `models\exported\tcga\requirements_tcga.txt` :

```text
scikit-learn==1.6.1
pandas==2.3.3
numpy==2.1.3
joblib==1.6.0
xgboost==3.4.1
```

Le fichier MRI `models\checkpoints\irm_3d\requirements_irm.txt` définit :

```text
torch==2.11.0+cu130
numpy==2.1.3
pandas==2.3.3
scikit-learn==1.6.1
nibabel==5.4.2
scipy==1.16.3
```

Ces pins n'ont pas été installés dans l'environnement de test. `torchvision` n'est pas déclaré dans ce fichier; le notebook 2D l'importe. Pour reproduire un environnement TCGA propre sous PowerShell depuis la racine du projet :

```powershell
py -3.12 -m venv .venv-tcga-recovery
.\.venv-tcga-recovery\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r models\exported\tcga\requirements_tcga.txt
```

Pour le pipeline MRI CUDA versionné du projet (à utiliser seulement si le pilote/GPU prend en charge CUDA 13.0) :

```powershell
py -3.12 -m venv .venv-mri-recovery
.\.venv-mri-recovery\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 -r models\checkpoints\irm_3d\requirements_irm.txt torchvision==0.26.0+cu130
```

La commande MRI n'a pas été exécutée pendant cet audit. Pour un environnement CPU, sélectionner explicitement des roues PyTorch compatibles CPU au lieu d'installer ces roues CUDA; ne pas mélanger les variantes CPU/CUDA ni remplacer les versions épinglées sans tests.

## 7. Plan précis de restauration

### Première priorité : restaurer le classifieur 2D en banc d'essai

1. Utiliser `photo2dnew.ipynb` comme source de vérité; enregistrer son architecture/transforms/cible dans une fonction de preprocessing testée et versionnée.
2. Conserver le chargement strict (`strict=True`) des cinq checkpoints et vérifier leurs SHA-256 avant utilisation.
3. Reproduire le test OOF déjà vérifié sur un jeu de validation compatible, puis reproduire l'évaluation patient-level complète à partir du dataset LGG local.
4. Ne pas interpréter la sortie comme présence tumorale; ce modèle distingue G2 et G3 parmi des coupes déjà sélectionnées avec un masque. Son AUC historique faible empêche d'en faire un résultat utile sans étude supplémentaire.
5. Ne pas activer l'upload de coupes arbitraires tant qu'une politique de sélection/agrégation sans vérité terrain n'a pas été définie et évaluée indépendamment.

### Seconde piste : restaurer le classifieur 3D d'IDH

1. Retrouver/télécharger le dataset UCSF-PDGM v5 exact et ses métadonnées; conserver les identifiants de sujet et splits sans chevauchement.
2. Reprendre le code du notebook pour orientation/espacement, T1c/FLAIR, crop guidé par masque, z-score non nul et interpolation `96³`; écrire des tests reproductibles pour les géométries NIfTI et la présence des modalités.
3. Retrouver un masque de segmentation valide pour chaque volume ou un modèle de segmentation entraîné et évalué séparément. Ne pas substituer Grad-CAM, un classifieur ou un masque décoratif.
4. Charger strictement les cinq folds; contrôler logits, transformation en probabilités et agrégation selon le protocole d'origine. Reproduire les résultats sur les splits documentés avant l'intégration.
5. Réévaluer sur un test patient indépendant; rapporter métriques/calibration et limites, sans reprendre les scores CSV comme preuve clinique.

### Corriger l'intégration génomique avant toute utilisation TCGA

1. Faire accepter au pipeline toutes les colonnes brutes dans l'ordre attendu par `OmicsPreprocessor.feature_names_in_` (34 306 ou 34 310) plutôt que de présélectionner `selected_features.json` en amont.
2. Vérifier noms, types et couverture des colonnes contre les tables de formation; signaler explicitement les features manquantes/incompatibles.
3. Ajouter un test de contrat utilisant seulement des données de test publiquement documentées, puis comparer les résultats au CSV d'évaluation sauvegardé. Ne pas exécuter de prédiction clinique sur les données de l'utilisateur pendant cette restauration.

### Segmentation

Retrouver un checkpoint et son script d'entraînement véritable, ou réentraîner ultérieurement un modèle supervisé avec volumes et masques d'experts, split patient-level et métriques Dice/IoU/bord/volume sur test indépendant. Tant que ces éléments n'existent pas, l'application doit afficher segmentation indisponible et ne produire aucune mesure de tumeur.

## 8. Éléments qui restent introuvables ou non validés

- Chemin local des volumes NIfTI UCSF-PDGM et son `UCSF-PDGM-metadata_v5.csv`; le notebook ne conserve qu'un glob Kaggle sans propriétaire/slug.
- Tables brutes TCGA biomarkers sur le disque local.
- Tout checkpoint de segmentation entraîné (U-Net ou autre).
- Définition d'une inférence 2D sur coupes non annotées, sans sélection basée sur le masque.
- Évaluation indépendante et répétable des métriques historiques; aucune revendication de validation clinique.
- Test d'inférence sur un volume UCSF-PDGM réel et comparaison à son label de référence.
- Prédictions TCGA via le service du projet après correction du schéma d'entrée.
- Autres volumes de stockage ou emplacements externes non visibles; les anciens répertoires de compatibilité Windows signalés plus haut n'ont pas pu être résolus.

## Récapitulatif final

| Dataset | Chemin absolu local retrouvé / chemin enregistré | Entraînement retrouvé | Modèle/checkpoint associé | Type de tâche | État |
|---|---|---|---|---|---|
| LGG MRI Segmentation | `C:\Users\dell\Downloads\archive (1)\lgg-mri-segmentation\kaggle_3m` (copie identique : `C:\Users\dell\Downloads\archive (1)\kaggle_3m`) | `C:\Users\dell\Downloads\photo2dnew.ipynb` | `C:\Users\dell\Downloads\BrainTumor_2D\grade_cnn2d_fold0.pt` … `grade_cnn2d_fold4.pt`; copies sous `C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\models\checkpoints\irm_2d` et `...\models\exported\mri_2d` | IRM 2D, grades G2/G3 | Dataset et poids disponibles; techniquement testable sur coupes positives, AUC faible, non prêt pour upload générique. |
| UCSF-PDGM v5 | **Non retrouvé localement**; chemin enregistré Kaggle : `/kaggle/input/**/UCSF-PDGM-*_nifti`, métadonnées `/kaggle/input/**/UCSF-PDGM-metadata_v5.csv` | `C:\Users\dell\Downloads\irm-celebrales.ipynb` | `C:\Users\dell\Downloads\BrainTumor_IRM\idh_cnn_fold0.pt` … `idh_cnn_fold4.pt`; copies sous `C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\models\checkpoints\irm_3d` et `...\models\exported\irm` | IRM 3D, IDH | Modèle récupérable après réacquisition dataset/masques et tests réels. |
| TCGA biomarkers | **Tables brutes non retrouvées localement**; chemin enregistré Kaggle : `/kaggle/input/datasets/islameouh/biomarkers` | `C:\Users\dell\Downloads\braintumor-ai-biomarkers.ipynb` | `C:\Users\dell\Downloads\BrainTumor_TCGA\{idh,mgmt,grade}_model.joblib`; copies sous `C:\Users\dell\Downloads\BrainTumor-main\BrainTumor-main\models\exported\tcga` | Génomique multi-omics | Poids chargeables; données brutes absentes; correction du contrat 34k→100 colonnes nécessaire. |

Les chemins `/kaggle/input/...` sont des chemins du runtime Kaggle inscrits dans les notebooks; ils ne sont pas des chemins Windows disponibles sur cet ordinateur. Les présenter comme chemins absolus locaux serait inexact.
