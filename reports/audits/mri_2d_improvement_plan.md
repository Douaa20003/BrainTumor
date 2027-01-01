# Plan d'amélioration IRM 2D et de segmentation LGG

## Résumé décisionnel

- **Classification actuelle : ne pas activer.** Les 109 scores CNN out-of-fold (OOF), un par patient tenu hors de son fold, donnent une AUC de **0,516**. Au seuil descriptif de 0,5, 49 patients sur 109 sont mal classés. Ce résultat est proche du hasard et n'est pas une validation externe.
- **Cause majeure de non-transférabilité :** pendant l'entraînement, les coupes étaient filtrées avec les masques de référence, puis leurs scores étaient moyennés par patient. Une image importée seule ne fournit ni cette sélection oracle ni la même unité d'évaluation.
- **Segmentation : jeu d'entraînement exploitable sous réserve d'un protocole contrôlé.** Les 3 929 images ont chacune un masque apparié; les masques sont binaires (0/255). Aucun poids de segmentateur entraîné n'a été retrouvé.
- Aucune architecture n'est entraînée ou recommandée comme solution clinique dans ce rapport. Aucun checkpoint, dataset, notebook ni écran Streamlit n'a été modifié.

## 1. Ressources et périmètre inspectés

Dataset source :

```text
C:\Users\dell\Downloads\archive (1)\lgg-mri-segmentation\kaggle_3m
```

Le dossier contient `data.csv`, les TIFF d'images et les TIFF `*_mask.tif`. Les ressources d'entraînement et d'évaluation dans le projet sont :

- Notebook : `C:\Users\dell\Downloads\photo2dnew.ipynb`
- Checkpoints : `models/checkpoints/irm_2d/grade_cnn2d_fold0.pt` à `grade_cnn2d_fold4.pt`
- Exports : `models/exported/mri_2d/patients_oof.csv`, `results_2d.csv`, `fusion2d_config.json` et `fusion2d_lr.joblib`
- Audit antérieur des poids et de leur chargement : [dataset_and_training_recovery_report.md](./dataset_and_training_recovery_report.md)
- Audit des contrats de checkpoints : [mri_model_compatibility_report.md](./mri_model_compatibility_report.md)

Le notebook a été lu statiquement; il n'a pas été exécuté. Les calculs de ce rapport portent sur les métadonnées et les prédictions OOF exportées, pas sur une nouvelle image.

## 2. Cohorte de classification et performance OOF

### Labels et nombre effectif de patients

`data.csv` contient 110 patients uniques et 18 colonnes. Le grade est absent pour un patient. Le notebook définit `grade = (neoplasm_histologic_grade == 2)` :

| Classe | Encodage | Patients |
|---|---:|---:|
| G2 | 0 | 51 |
| G3 | 1 | 58 |
| Total avec grade | — | 109 |
| Grade manquant | — | 1 |

Le déséquilibre patient est modeste (51 contre 58); il n'explique pas à lui seul une AUC proche de 0,5.

### Scores sauvegardés et erreurs

`patients_oof.csv` contient 109 patients uniques, chacun associé à un fold et à un score `p_cnn`. Les labels de ce fichier concordent avec les grades de `data.csv` pour les 109 patients. Les scores sont finis et dans `[0,1]`, mais cela ne démontre ni leur calibration ni leur utilité clinique.

Recalcul direct sur ces scores OOF patient-level :

| Mesure | Résultat |
|---|---:|
| AUC du score CNN OOF | **0,516** |
| Exactitude au seuil descriptif 0,5 | 0,550 |
| Exactitude équilibrée au seuil 0,5 | 0,542 |
| Brier score | 0,363 |
| Patients incorrects au seuil 0,5 | **49 / 109** |

Matrice de confusion, lignes = classe vraie et colonnes = classe prédite, ordre G2 puis G3 :

|  | Prédit G2 | Prédit G3 |
|---|---:|---:|
| Vrai G2 | 21 | 30 |
| Vrai G3 | 19 | 39 |

Le modèle émet donc 30 faux G3 et manque 19 G3 à ce seuil. Les AUC fold-level sont respectivement 0,458, 0,533, 0,500, 0,512 et 0,618, sur des folds de 21 ou 22 patients. La variation entre petits folds est importante.

`results_2d.csv` rapporte également une AUC de 0,475 (moyenne CV 0,476 ± 0,054) pour « CNN 2D seul ». Dans le notebook, cette ligne évalue une régression logistique sur `logit_cnn`, pas directement l'AUC calculée sur les probabilités CNN OOF ci-dessus. Il faut conserver cette distinction lors de toute comparaison.

### Sélection des coupes et fuites possibles

- Le notebook part des patients ayant un grade, affecte les 109 patients à `StratifiedKFold(5, shuffle=True, random_state=42)`, puis associe les coupes de chaque patient à son fold. Comme une ligne de métadonnées correspond à un patient, les prédictions CNN OOF sauvegardées ne montrent pas de chevauchement de patients entre l'entraînement du fold et sa validation.
- Le filtrage est fait **avec le masque de vérité terrain** (`area > 0`). Parmi les 3 841 coupes des 109 patients gradés, seules 1 348 coupes avec tumeur sont utilisées. Les coupes sans tumeur et le patient sans grade sont exclus. Cette sélection n'est pas reproductible sur un nouvel upload non annoté.
- Le modèle reçoit des coupes corrélées et répète le grade patient sur chaque coupe; les patients avec davantage de coupes contribuent davantage aux mini-batches. Les 1 348 coupes ne sont donc pas 1 348 observations indépendantes.
- Le score du patient est la moyenne des probabilités des coupes positives; une entrée unique dans la page Analyser ne suit pas ce protocole et ne peut pas être présentée comme une classification patient-level équivalente.
- **Risque à corriger pour la fusion :** la CV du méta-modèle utilise les mêmes folds que ceux ayant produit `p_cnn`. Pour évaluer un fold du méta-modèle, les scores OOF des patients d'entraînement du méta-modèle peuvent provenir de CNN ayant appris sur des patients du fold de validation du méta-modèle. La mesure de la fusion doit être refaite avec stacking imbriqué, où chaque prédiction de méta-entraînement est produite sans accès au fold externe tenu à l'écart.
- Le notebook tente de créer ResNet-18 avec les poids torchvision `DEFAULT`, mais attrape toute exception et retombe silencieusement sur `weights=None`; l'indicateur `PRE` doit être vérifié et enregistré à chaque entraînement.
- Aucun jeu de test externe indépendant ni calibration prospective n'est documenté.

## 3. Contrat récupéré du CNN 2D

Le notebook décrit un ResNet-18 torchvision avec `fc = Linear(512, 1)`, une sortie logit binaire entraînée avec `BCEWithLogitsLoss`. L'exécution enregistrée indique que les poids pré-entraînés étaient disponibles.

| Étape | Contrat observé |
|---|---|
| Données initiales | TIFF RGB, 256 × 256; le notebook charge les coupes retenues en `[N, 3, 256, 256]`. |
| Mise à l'échelle | Conversion float puis division par 255. |
| Taille | Interpolation bilinéaire vers 224 × 224, `align_corners=False`. |
| Normalisation | Moyenne ImageNet `[0.485, 0.456, 0.406]`, écart-type `[0.229, 0.224, 0.225]`. |
| Augmentation d'entraînement | Flips horizontal/vertical aléatoires et multiplicateur d'intensité entre 0,95 et 1,05. Aucun de ces changements aléatoires n'est appliqué en validation. |
| Sortie | Sigmoïde du logit; classe cible G3 si `grade=1`. |
| Agrégation historique | Moyenne des scores des coupes tumorales pour former le score OOF du patient. |

Les éléments ci-dessus reconstruisent le protocole d'entraînement, mais ne résolvent pas le problème d'entrée pour un utilisateur : le masque qui définissait les coupes à fournir manque à l'inférence. Aucun nouveau choix de fold, d'ensemble, de seuil ou de politique de sélection ne doit être inventé.

L'export `fusion2d_lr.joblib` est un autre objet : sa configuration énumère 34 variables, soit âge/sexe, des variables de clusters et `logit_cnn`. Il ne peut pas remplacer le classifieur d'image quand ces variables ne sont pas présentes.

## 4. Expériences de classification à réaliser avant toute activation

1. **Geler le protocole de référence** : versions et SHA-256, chargement strict des cinq `state_dict`, classe positive, normalisation et dimensions; retirer le fallback silencieux vers des poids ImageNet non chargés ou aléatoires.
2. **Reproduire l'OOF CNN** avec les folds de patients enregistrés et les masques LGG. Rapporter scores de coupes et métriques patient-level; contrôler la concordance avec `patients_oof.csv`.
3. **Corriger la validation de fusion** par nested CV patient-level avant de présenter un résultat `fusion2d_lr`.
4. **Définir l'unité d'inférence** : soit fournir plusieurs coupes/volume et agréger selon un contrat entraîné, soit développer une tâche explicitement slice-level. Ne pas attribuer une performance patient-level à une image seule.
5. **Comparer des modèles à protocole identique** sur les mêmes folds patient-level : ResNet-18 baseline, EfficientNet-B0 et DenseNet121. Évaluer les modèles avec et sans pré-entraînement, en consignant les poids initiaux effectifs.
6. Utiliser une validation de modèle imbriquée pour choisir l'architecture et les hyperparamètres; garder un test patient indépendant intact jusqu'à la fin. Avec seulement 109 patients gradés, les métriques par fold seront incertaines; compléter idéalement par une cohorte externe compatible.
7. Rapporter AUC ROC et PR, sensibilité/spécificité, exactitude équilibrée, matrice de confusion, intervalles d'incertitude et calibration. Le seuil et la calibration sont déterminés sur validation seulement, jamais sur le test. Comparer à un modèle de base et au déséquilibre de classe.
8. Si les résultats restent proches du hasard, arrêter l'intégration de classification et rechercher d'abord une meilleure cible, davantage de patients ou un jeu de données externe. Changer d'architecture seul ne corrige ni la sélection oracle ni l'effectif patient.

### Comparaison d'architectures (sans entraînement)

| Architecture | Atouts pour cette étude | Limites et recommandation |
|---|---|---|
| ResNet-18 | Baseline résiduelle relativement compacte; contrat existant et poids pré-entraînés disponibles. | Le score OOF actuel est quasi aléatoire. Garder comme baseline reproductible, pas comme modèle à déployer. |
| EfficientNet-B0 | Bon compromis capacité/coût; candidat raisonnable à tester en transfert d'apprentissage sur petites images. | Une résolution ou normalisation différente changerait le protocole. Ne pas supposer qu'il améliorera les résultats; contrôler le surapprentissage par patient. |
| DenseNet-121 | Réutilisation dense des caractéristiques, baseline intéressante pour textures et petits détails. | Plus de calcul/mémoire et capacité non négligeable pour 109 patients. Tester seulement dans le même protocole patient-level. |
| CNN plus léger (p. ex. MobileNetV3-small) | Référence peu coûteuse et utile pour distinguer gain d'architecture et artefacts d'entraînement. | Peut manquer de capacité; un score faible reste possible. |

La recommandation n'est pas de sélectionner aujourd'hui un successeur, mais de corriger d'abord le contrat de coupe et l'évaluation patient-level. L'architecture sera choisie sur les résultats de validation, pas sur sa réputation.

## 5. Faisabilité d'un segmentateur LGG

Audit local des fichiers :

| Mesure | Résultat |
|---|---:|
| Images TIFF | 3 929 |
| Masques TIFF | 3 929 |
| Paires exactes | 3 929 |
| Images sans masque / masques sans image | 0 / 0 |
| Dimensions image | 256 × 256 × 3, mode RGB |
| Dimensions masque | 256 × 256, mode niveaux de gris |
| Valeurs rencontrées dans les masques | 0 et 255 |
| Masques sans pixels tumoraux | 2 556 |
| Masques avec pixels tumoraux | 1 373 |
| Patients représentés | 110 |
| Patients avec au moins une coupe positive | 110 |
| Coupes positives par patient | 3 à 37 |

Le stockage RGB ne prouve pas que les canaux représentent trois séquences IRM. Le protocole doit vérifier leur sémantique; les convertir en niveaux de gris ou les traiter comme trois modalités sans preuve modifierait les données.

**Conclusion segmentation :** les paires et masques binaires constituent un jeu supervisé utilisable pour préparer un entraînement 2D au niveau coupe. Les 110 patients et la répétition de coupes limitent toutefois la généralisation; il n'existe aucun segmentateur entraîné à restaurer.

### Protocole proposé

- Baseline : U-Net 2D binaire, entrée RGB uniquement si les trois canaux sont confirmés comme représentation à conserver, sortie d'un logit de masque par pixel. L'U-Net du projet (`src/brain_tumor_ai/models/unet2d.py`) est générique (4 canaux d'entrée, 3 sorties par défaut) et n'est pas directement le contrat LGG; aucun poids entraîné associé n'a été trouvé.
- Séparation **avant toute augmentation ou génération de coupes** au niveau patient. Exemple de partition approximative pour les 110 patients : 77 entraînement, 16 validation, 17 test. Équilibrer autant que possible le grade disponible et la charge tumorale; un patient reste entièrement dans une seule partition.
- Entraîner sur les paires image-masque d'entraînement uniquement. Le seuil binaire est choisi sur validation; le test n'est consulté qu'une fois. Ne pas sélectionner les coupes de validation/test pour le modèle de classification via leur masque de vérité terrain.
- Perte initiale : combinaison BCE-with-logits et Dice, à comparer à une perte Dice/Tversky si la rareté des pixels tumoraux le justifie. Augmentations spatiales et d'intensité doivent être identiques sur image et masque; interpolation bilinéaire pour image, nearest-neighbor pour masque.
- Mesures principales sur test : Dice et IoU par patient/coupe, moyennes et médianes, sensibilité, précision, rappel et proportion de masques vides correctement traités. Rapporter séparément les coupes positives et négatives; l'exactitude pixel seule serait trompeuse car le fond domine.
- Comparaison ultérieure : U-Net++ seulement après une baseline stable; sa complexité accrue peut surajuster 110 patients. Une autre architecture de segmentation ne doit être ajoutée que si l'U-Net de référence révèle une limite mesurable.

Les comptes de masques vides décrivent des coupes sans pixels annotés, pas des patients sains : chacun des 110 patients a au moins une coupe annotée positive. Ce dataset ne suffit donc pas à valider un classifieur patient « tumeur / sain ».

## 6. Architecture future de BRAIN COUNCIL AI

Garder deux modèles, deux contrats et deux statuts indépendants :

1. **Entrée/contrôle qualité** : accepter uniquement un format traité par un pipeline validé; contrôler dimensions, canaux et intégrité. Distinguer une coupe 2D d'un volume et ne pas qualifier d'IRM une image uniquement par son extension.
2. **Segmentation** : segmentateur binaire entraîné sur LGG; produire un masque de pixels et le superposer en rouge à l'image d'origine. Le contour ne provient que du masque prédit; si le segmentateur est absent ou invalide, afficher « segmentation indisponible » sans contour.
3. **Classification** : classifieur G2/G3 séparé, consommant l'unité d'entrée fixée lors de son entraînement. Si le contrat est multi-coupes, conserver les coupes et l'agrégation au niveau examen/patient; ne pas substituer une coupe unique sans validation.
4. **Rapport** : identifier modèles/versions/checkpoints, tâche exacte, données d'entrée, scores issus du modèle, agrégation et métriques de validation; séparer clairement classification de grade et segmentation. Ne pas appeler les scores calibrés/probabilités cliniques tant que la calibration n'est pas évaluée.
5. **Historique** : persister le résultat et les références d'artefacts uniquement après une inférence réelle et traçable; les résultats d'entraînement ou OOF ne doivent jamais être réutilisés comme prédiction d'un upload.

## 7. Plan de travail réaliste et restrictions respectées

1. Verrouiller le split patient-level et produire un manifeste reproductible des paires et labels.
2. Reproduire les métriques OOF de classification, puis corriger l'évaluation de stacking.
3. Entraîner, après autorisation séparée, une seule baseline U-Net et évaluer sur un test patient-level intact.
4. Comparer les architectures de classification seulement après définition d'une entrée utilisable sans masque de vérité terrain.
5. Intégrer d'abord le segmentateur avec overlay vérifié; intégrer le classifieur seulement si ses métriques et son unité d'inférence correspondent à celles présentées dans le rapport.

Pour cette mission, aucun entraînement, chargement de checkpoint, modification de donnée, prédiction nouvelle, modification de page Streamlit ou modification de checkpoint n'a été effectué.
