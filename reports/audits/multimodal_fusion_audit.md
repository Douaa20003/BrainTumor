# Audit technique de la fusion multimodale

Date de l'audit : 2026-12-25
Périmètre : lecture du code, des configurations et des artefacts actuellement présents dans le dépôt. Aucune prédiction n'a été lancée.

## Verdict

**Le modèle central de fusion multimodale est non opérationnel dans l'application.** Le dépôt contient des artefacts de classification par modalité et deux artefacts de fusion aval (IRM 2D + variables de clusters; IRM 3D + données cliniques/MGMT). Il ne contient pas de modèle ni de fonction qui prenne conjointement les trois modalités TCGA, IRM 3D et IRM 2D. La page Streamlit désactive explicitement l'analyse multimodale.

Les termes « confirmé dans le code », « confirmé par artefact » et « inconnu » sont employés ci-dessous pour distinguer les niveaux de preuve. La présence de fichiers de métriques ou d'OOF n'est pas une preuve d'une prédiction opérationnelle.

## 1. Architecture réellement présente

### Code d'application

- `src/brain_tumor_ai/services/models.py` définit le service `tcga_predict` (lignes 64–85), le contrôle de disponibilité `tcga_inference_status` (47–57) et un inventaire de fichiers (`inventory`, 59–62). Ce service charge un modèle TCGA correspondant à une cible, sélectionne les colonnes sauvegardées, appelle `predict` et `predict_proba`, puis inverse les classes avec l'encodeur. Il ne charge aucun CNN ni modèle de fusion.
- `app/streamlit_app.py` (lignes 758–834) expose les options TCGA, IRM 2D, IRM 3D et Fusion multimodale. Le seul appel d'inférence est `tcga_predict(target, frame)` (ligne 813). IRM 2D et IRM 3D affichent une indisponibilité (826–831); la branche multimodale affiche « Fusion multimodale indisponible » et précise qu'aucun manifeste patient commun ou pipeline reproductible d'alignement n'est disponible (832–834).
- Aucun autre fichier Python ne référence `fusion_lr.joblib`, `fusion2d_lr.joblib`, `fusion_config.json` ou `fusion2d_config.json` pour les charger ou effectuer une fusion. La recherche des références dans les scripts, notebooks, configurations et documentation n'a trouvé que le service TCGA, l'interface désactivée et les fichiers de rapport/configuration.

### Artefacts présents

Inventaire constaté sous `models/` :

- IRM 2D, dans `models/exported/mri_2d/` et une copie dans `models/checkpoints/irm_2d/` : cinq `grade_cnn2d_fold0.pt` à `grade_cnn2d_fold4.pt`, chacun de 44 788 619 octets; `fusion2d_lr.joblib` (3 809 octets); `fusion2d_config.json` (778 octets); `results_2d.csv` (145 octets). `models/exported/mri_2d/` contient aussi `patients_oof.csv` (12 595 octets).
- IRM 3D, dans `models/exported/irm/` : cinq `idh_cnn_fold0.pt` à `idh_cnn_fold4.pt`, chacun de 1 210 971 octets; `fusion_lr.joblib` (1 553 octets); `fusion_config.json` (214 octets); `config_irm.json` (38 octets); `cnn_probs.csv`, `features_irm.csv`, `labels_clean.csv`, `splits.csv`, `results_ml.csv` et `results_final.csv`.
- Une seconde copie des cinq checkpoints 3D, du modèle de fusion, des configurations et résultats se trouve dans `models/checkpoints/irm_3d/`.
- TCGA, dans `models/exported/tcga/` : `idh_model.joblib` (2 457 761 octets), `mgmt_model.joblib` (2 445 457), `grade_model.joblib` (2 862 922), trois encodeurs `.joblib`, `selected_features.json`, `metadata.json`, `final_metrics.json` et `custom_transformers.py`.

Les tailles sont celles observées sur disque pendant cet audit. Les artefacts TCGA et les fichiers de fusion n'ont pas été désérialisés ou exécutés pendant cet audit. Leur présence ne certifie donc pas ici leur chargement dans le runtime courant.

## 2. Contrat des branches

| Branche | Contrat confirmé | Sortie/artefacts | État dans l'application |
|---|---|---|---|
| TCGA | Le code `tcga_feature_requirements` lit `selected_features.json`; `tcga_predict` attend un DataFrame non vide avec les colonnes nommées et ordonnées par ce JSON pour la cible IDH, MGMT ou GRADE. Les modèles bruts attendent chacun 34 306 à 34 310 variables d'après l'audit antérieur des pipelines exportés; les 100 variables sélectionnées désignent leur schéma de sortie de prétraitement, pas l'entrée brute. Le prétraitement réside dans les pipelines sérialisés/custom transformers. | Un modèle et un encodeur `.joblib` par cible; prédiction de classe, probabilités si disponibles, libellés décodés. `metadata.json` mentionne LogisticRegression pour IDH/MGMT et RandomForest pour GRADE, 100 features et 5 folds. | Seule branche effectivement câblée au service Streamlit. Disponibilité dépend des versions de `requirements_tcga.txt` et des artefacts. Aucun modèle central ne combine les trois cibles TCGA. |
| IRM 3D | `config_irm.json` indique les modalités `T1c` et `FLAIR`, taille 96. L'audit antérieur des poids a relevé une première convolution à deux canaux et une tête scalaire. Architecture exacte et prétraitement complet ne sont pas établis par le code livré; le `UNet3D` local est un U-Net de segmentation 4 canaux/3 sorties, incompatible avec ces poids. | Cinq checkpoints `.pt`, `fusion_lr.joblib`, et exports CSV. `fusion_config.json` énumère exactement `age`, `sex`, `mgmt_indeterminate`, `mgmt_negative`, `mgmt_positive`, `mgmt_unknown`, `logit_cnn` (7 entrées) et donne `w_A`, `w_B`, `auc_A_tcga`, `auc_B_ucsf`. | Désactivée. Aucun chargeur/inférence 3D n'est appelé par la page. |
| IRM 2D | L'audit d'artefacts antérieur a établi des poids de forme ResNet18 compatibles, entrée à 3 canaux, tête scalaire; la configuration indique `img_size: 224`, `grade_1_is: G3`. Le protocole du notebook retrouvé sélectionne des coupes tumorales avec masques, ce qui ne fournit pas directement une règle de sélection sans masque pour un nouveau patient. | Cinq checkpoints `.pt`; `fusion2d_lr.joblib`; config de fusion de 34 colonnes, dont âge, sexe, clusters omiques et `logit_cnn`; patients OOF et métriques. | Désactivée. Le code local `UNet2D` est un segmentateur 4 canaux/3 sorties, et n'est pas l'architecture de classification des checkpoints. Aucun appel du modèle ou de la fusion 2D par Streamlit. |

**Inconnus** : les conventions exactes d'entrée brute TCGA (plateforme, unités, normalisations en amont), le prétraitement complet et l'architecture source IRM 3D, les dépendances exactes des checkpoints de fusion, et l'identité/alignement des patients entre les cohortes. Les CSV exportés ne constituent pas un manifeste d'alignement entre les trois branches.

## 3. Audit des mécanismes de fusion

### Artefact de fusion IRM 2D

`models/exported/mri_2d/fusion2d_config.json` spécifie, dans cet ordre, 34 colonnes :

1. `age_at_initial_pathologic`, `gender`;
2. RNASeqCluster `-1`, `1`, `2`, `3`, `4`;
3. MethylationCluster `-1`, `1`, `2`, `3`, `4`, `5`;
4. miRNACluster `1`, `2`, `3`, `4`;
5. CNCluster `-1`, `1`, `2`, `3`;
6. RPPACluster `-1`, `1`, `2`, `3`, `4`;
7. OncosignCluster `-1`, `1`, `2`, `3`;
8. COCCluster `1`, `2`, `3`;
9. `logit_cnn`.

La présence de variables cliniques/cluster et d'une sortie CNN montre une fusion tardive de caractéristiques/prédiction dans l'artefact expérimental 2D. La configuration nomme `fusion2d_lr.joblib`; l'algorithme exact, les classes internes, l'imputation, l'encodage de `gender`, les types et les règles de valeurs manquantes n'ont pas été réinspectés par désérialisation ici. Il n'existe pas de code d'application qui construise ce vecteur et appelle le joblib.

### Artefact de fusion IRM 3D

`models/exported/irm/fusion_config.json` décrit un autre contrat de 7 colonnes (ordre listé ci-dessus) incluant `logit_cnn` et des indicateurs one-hot MGMT. Il cite TCGA et UCSF, ainsi que des métriques/poids. Cela correspond à une expérience de fusion aval clinique/IRM-CNN distincte; ce JSON ne décrit ni les 34 caractéristiques de la fusion 2D, ni une fusion simultanée 2D+3D+génomique.

### Fusion centrale à trois modalités

Aucun pipeline, estimateur, ordre global de variables, scaler/encodeur commun ou schéma de jonction réunissant TCGA + IRM 3D + IRM 2D n'a été trouvé. Les deux fichiers `fusion_lr.joblib` et `fusion2d_lr.joblib` ont des contrats différents et des répertoires/modalités distincts. Ils ne démontrent pas une fusion à trois branches. Les modèles TCGA IDH/MGMT/GRADE sont des estimateurs cibles séparés; aucun code ne combine leurs sorties avec les deux CNN.

## 4. Dépendances et disponibilité

- Le projet requiert Python `>=3.11,<3.13`; les dépendances générales déclarent NumPy, Streamlit, pandas, joblib et scikit-learn dans `pyproject.toml`. Les dépendances deep learning (Torch et MONAI) sont optionnelles sous l'extra `medical`.
- `models/exported/tcga/requirements_tcga.txt` fixe scikit-learn 1.6.1, pandas 2.3.3, NumPy 2.1.3, joblib 1.6.0 et xgboost 3.4.1. Le service compare ses versions runtime à ce contrat avant prédiction.
- `models/exported/irm/requirements_irm.txt` existe, mais sa compatibilité avec le runtime courant et les versions d'origine n'a pas été testée dans cet audit.
- PyTorch/torchvision et les dépendances d'images/volumes nécessaires aux deux branches IRM ne sont pas rendues obligatoires par `pyproject.toml`. Aucun test de chargement ou d'inférence n'a été effectué.
- Les fichiers 2D/3D existent sur disque aux chemins inventoriés, mais l'architecture et le preprocessing de production ne sont pas branchés et restent insuffisamment documentés. L'existence des poids n'implique pas l'inférence.
- Les modèles joblib de fusion existent; aucun service ne les charge. Leur fonctionnement effectif dans l'environnement courant n'est donc pas confirmé par ce rapport.

## 5. Point d'entrée Streamlit et résultats affichés

Dans `app/streamlit_app.py`, page « Analyser » :

1. La branche « Biomarqueurs TCGA » accepte un CSV, lit le DataFrame avec pandas, choisit une cible et appelle `tcga_predict(target, frame)`.
2. Le service renvoie par ligne un label, classes, probabilités, nom du modèle, SHA-256 et versions.
3. Streamlit affiche les prédictions et probabilités, enregistre un résultat terminé dans SQLite et permet un export JSON.
4. Les branches IRM 2D et IRM 3D ne lancent aucun traitement. La branche « Fusion multimodale » ne lance aucune fonction et affiche son indisponibilité.

Les pages d'accueil mentionnent la fusion comme capacité envisagée/plateforme, mais ces textes ne constituent pas une implémentation d'inférence.

## 6. Impact précis du dataset LGG manquant

- **Chargement du modèle central** : il n'existe pas de modèle central unique à charger. Le dataset LGG n'est pas nécessaire pour charger isolément un joblib de fusion si ses dépendances sont compatibles, mais aucun chargement de ce type n'est fait par l'application.
- **Nouvelle prédiction IRM 2D** : le dataset LGG d'entraînement n'est pas, en principe, une entrée obligatoire d'un CNN déjà entraîné. En revanche, le pipeline livré ne fixe pas une sélection de coupes utilisable sans masques; le dataset original est nécessaire à l'expérience rétrospective demandée et à la vérification du protocole, pas à la simple sérialisation des poids. Sans règle d'inférence validée, une nouvelle prédiction 2D fidèle n'est pas justifiée.
- **Fusion 2D** : le joblib attend aussi 33 variables cliniques/cluster. Le CNN seul ne suffit pas, et `logit_cnn` doit être produit selon une stratégie documentée. Les données LGG complètes ne remplacent pas automatiquement les variables manquantes.
- **Fusion multimodale complète** : l'absence du LGG empêche l'expérience rétrospective 2D décrite, mais le blocage plus fondamental est l'absence d'un modèle/contrat commun et d'un manifeste patient reliant les trois modalités. Retrouver le LGG seul ne rendrait pas cette fusion opérationnelle.
- **TCGA + IRM 3D sans 2D** : aucun contrat de fusion exécutable pour cette combinaison n'est exposé dans Streamlit. L'artefact 3D listant `age`, `sex`, MGMT one-hot et `logit_cnn` suggère une fusion expérimentale clinique + CNN 3D, pas un appel combinant les modèles TCGA bruts, les volumes et leur identité patient. On ne peut donc pas conclure qu'une prédiction TCGA+3D est disponible.
- **Modalités manquantes** : aucun mécanisme de gestion de modalité manquante n'est implémenté pour la fusion. L'interface bloque les modalités et la fusion au lieu de produire une sortie partielle.

## 7. Risques méthodologiques et limites

1. L'alignement patient entre cohortes et modalités est absent ou non vérifiable localement; les identifiants et populations UCSF/TCGA ne sont pas établis comme appariés.
2. La fusion 2D s'appuie sur une sortie CNN OOF issue d'un protocole expérimental; les audits précédents ont relevé une fuite dans la validation CV du stacking. Les métriques exportées ne sont pas une validation indépendante sans correction de cette procédure.
3. La sélection des coupes 2D utilisait des masques annotés disponibles dans le dataset, absents pour un nouveau patient. Une politique de sélection de remplacement changerait la distribution d'entrée.
4. Les résultats CSV/OOF et métriques sont des sorties historiques; ils ne constituent ni des prédictions de l'application ni une validation clinique.
5. Le nom d'un fichier `fusion*_lr.joblib` et un JSON de colonnes ne suffisent pas à confirmer la reproductibilité, les classes, les transformations et le comportement avec valeurs manquantes.

## 8. Conclusion par niveau de preuve

### Confirmé dans le code

- `tcga_predict` est l'unique fonction de prédiction tabulaire appelée depuis Streamlit.
- IRM 2D, IRM 3D et fusion multimodale sont désactivées dans la page « Analyser ».
- Aucun code Python retrouvé n'appelle les deux modèles joblib de fusion.
- Les architectures U-Net livrées ne sont pas les classifieurs CNN auxquels les audits antérieurs associent les checkpoints.

### Confirmé par les artefacts/configurations

- Les artefacts TCGA, cinq checkpoints 2D, cinq checkpoints 3D et deux modèles/configurations de fusion distincts existent aux chemins détaillés.
- La fusion 2D annonce 34 colonnes, dont `logit_cnn`; la config 3D annonce sept colonnes, dont `logit_cnn` et des indicateurs MGMT.
- La configuration IRM 3D attend T1c et FLAIR avec taille 96; la config 2D annonce une taille de 224 et un mapping de classe.

### Inconnu ou non validé ici

- Le chargement effectif des joblib fusion et leurs classes/transformations internes dans l'environnement actuel.
- Une procédure de prédiction robuste pour chacune des branches IRM, en particulier sélection des coupes 2D et architecture/prétraitement 3D.
- Une cohorte, un identifiant patient et un protocole commun alignant les trois branches.
- Une stratégie, des poids ou un méta-modèle qui réalise une fusion simultanée des trois modalités.

**Verdict final : modèle central non opérationnel.** Il existe des modèles et des résultats expérimentaux par modalité, mais aucun prédicteur central à trois modalités intégré ou suffisamment spécifié pour effectuer une prédiction reproductible. La fusion ne doit pas être activée dans Streamlit sur la base des seuls artefacts actuels.
