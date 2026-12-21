# Audit technique et scientifique final — BRAIN COUNCIL AI

État examiné le 21 décembre 2026. Aucun fichier de patients n’a été ouvert, exporté ou ajouté. Les poids et fichiers de métriques existants sont restés intacts.

## Résumé des statuts

| Domaine | Statut | Preuve principale |
| --- | --- | --- |
| Application Streamlit et authentification SQLite | VALIDÉ | `app/streamlit_app.py`, `services/auth.py`, tests d’inscription/session/profil |
| Historique et indicateurs SQLite par utilisateur | VALIDÉ | `services/store.py`, requêtes filtrées par `user_email`, test d’isolation |
| TCGA | PARTIEL | Trois modèles, trois encodeurs et 100 features par cible présents; dépendances `joblib` et `scikit-learn` absentes du venv testé, aucun CSV de données local |
| IRM 2D | NON VALIDÉ pour l’inférence de l’application | Checkpoint ResNet classificatoire incompatible avec le U-Net 2D livré |
| IRM 3D | NON VALIDÉ pour l’inférence de l’application | Checkpoint classificatoire 2 canaux incompatible avec le U-Net 3D livré |
| Fusion multimodale | PARTIEL / NON VALIDÉ en application | Artefacts de fusion et résultats exportés présents; alignement patient, entraînement reproductible et pipeline d’inférence commun absents |
| Ollama | VALIDÉ au moment du test | `qwen2.5:3b` présent sur le service local et réponse réelle au prompt de vérification |
| MCP | PARTIEL | Serveur FastMCP en lecture seule présent; dépendance facultative `mcp` absente dans l’environnement testé |
| Datasets individuels | NON DISPONIBLES localement | `data/raw`, `data/processed` et `data/splits` ne contiennent que `.gitkeep`; aucun manifeste local |

## 1. Architecture générale

L’interface est une application Streamlit unique dans `app/streamlit_app.py`, avec composants de landing page dans `app/landing_components.py`. Les services sont dans `src/brain_tumor_ai/services/`. Les modèles U-Net, traitements, métriques et visualisations sont dans `src/brain_tumor_ai/models/`, `preprocessing/`, `evaluation/` et `visualization/`.

La base SQLite est configurée par `BRAIN_COUNCIL_DB` et pointe par défaut vers `data/brain_council.sqlite3`. Les tables présentes sont `users`, `contact` et `analyses`. Les valeurs de patients ne sont pas affichées dans ce rapport. Les fichiers SQLite sont maintenant exclus de Git par `.gitignore`.

## 2. Sources et état des datasets

Les « trois datasets » ne sont pas trois jeux de données locaux identifiables. Les preuves indiquent trois sources/cohortes mentionnées, sans données jointes :

| Source mentionnée | Emplacements et preuves | Échantillons locaux | Modalités/features et labels documentés |
| --- | --- | ---: | --- |
| BraTS via Synapse | `configs/remote_data.yaml`, `configs/data.yaml`, `docs/remote_dataset_guide.md`, notebooks Colab d’accès distant | 0 fichier image et aucun manifeste sous `data/` | `T1`, `T1ce`, `T2`, `FLAIR`; régions de sortie `WT`, `TC`, `ET`; édition officielle encore `pending_official_selection` |
| TCGA | `models/exported/tcga/selected_features.json`, `metadata.json`, `final_metrics.json`, modèles et encodeurs `.joblib` | Aucun CSV d’entraînement/test local; le compte d’échantillons n’est pas fourni dans les artefacts | 100 colonnes sélectionnées par cible `IDH`, `MGMT`, `GRADE`; les noms exacts sont dans le JSON de features |
| UCSF | Seulement mentionné dans `models/checkpoints/irm_3d/fusion_config.json` (`auc_B_ucsf`) et dans des résultats de fusion | 0 fichier patient ou manifeste | Aucun inventaire des modalités, variables ou labels UCSF n’est présent |

`data/raw`, `data/processed` et `data/splits` ne contiennent que des marqueurs `.gitkeep`. Aucun nombre de patients local ne peut donc être calculé pour BraTS, TCGA ou UCSF. Les notebooks d’exploration, prétraitement, entraînement et évaluation sont des squelettes avec des commentaires/étapes à fournir; ils ne contiennent ni sorties exécutées, ni manifeste exploitable, ni chargeurs complets.

## 3. Alignement et fusion multimodale

1. Les sources ne sont pas fusionnées dans un dataset multimodal présent dans le dépôt.
2. Il n’existe aucun manifeste commun ou fichier tabulaire de jointure local.
3. Aucun identifiant patient n’est disponible entre les sources; la cohérence des identifiants est invérifiable.
4. La synchronisation des images et des variables cliniques/omiques est invérifiable.
5. Les checkpoints ne prouvent pas à eux seuls que leurs patients ont été alignés.
6. Les fichiers `fusion2d_config.json` et `fusion_config.json`, les poids `fusion*_lr.joblib` et leurs CSV de métriques indiquent qu’une fusion de caractéristiques CNN/logit avec des variables cliniques/biomarqueurs a été évaluée par les artefacts exportés.
7. Ils ne fournissent pas le code d’entraînement correspondant, les tables jointes par patient, les transformations complètes, ni un contrat d’inférence reproductible.
8. `fusion_config.json` cite des métriques TCGA/UCSF et des colonnes âge/sexe/MGMT/logit CNN; cela ne démontre pas une fusion BraTS + TCGA + UCSF commune.
9. La fusion n’est pas utilisée dans l’application. L’interface la signale comme désactivée plutôt que d’assembler des modèles indépendants.

Conclusion : une expérimentation de fusion est suggérée par les exports, mais la fusion multimodale et son alignement ne sont pas validés de bout en bout.

## 4. Audit individuel des modèles

### IRM 2D

- Checkpoints : cinq fichiers `grade_cnn2d_fold0.pt` à `fold4.pt`, environ 44,8 Mo chacun.
- Preuve d’architecture : `torch.load(..., weights_only=True)` révèle des clés ResNet `conv1`, `layer1`…`layer4`, avec `conv1.weight` de forme `(64, 3, 7, 7)` et `fc.weight` `(1, 512)`. C’est un classifieur à 3 canaux et sortie scalaire.
- Contrat de configuration disponible : `fusion2d_config.json` donne `img_size: 224`, `grade_1_is: G3` et une liste de colonnes de fusion comprenant `logit_cnn`.
- Code du dépôt : `UNet2D` dans `src/brain_tumor_ai/models/unet2d.py` est un U-Net de segmentation à 4 entrées et 3 sorties. Le chargement strict des poids dans ce U-Net échoue.
- Preprocessing exact du classifieur, classe cible complète et fonction d’inférence : absents.
- Métriques exportées dans `results_2d.csv` : biomarqueurs seuls AUC CV moyen 0,72, écart-type 0,125, AUC globale 0,713; CNN seul 0,476 / 0,054 / 0,475; fusion biomarqueurs + CNN 0,72 / 0,121 / 0,707. Le CSV ne contient pas les prédictions ni les données permettant de reproduire ces chiffres.
- Compatibilité application : NON VALIDÉE. Aucun résultat IRM 2D n’est généré.

### IRM 3D

- Checkpoints : cinq fichiers `idh_cnn_fold0.pt` à `fold4.pt`, environ 1,21 Mo chacun.
- Preuve d’architecture : le premier poids 3D est de forme `(16, 2, 3, 3, 3)`; la tête contient `h.1.weight` `(1, 64)`. C’est un classifieur 3D à 2 canaux et sortie scalaire, avec code source de cette architecture absent.
- `config_irm.json` documente `T1c`, `FLAIR`, taille 96. `src/brain_tumor_ai/models/unet3d.py` est un U-Net de segmentation à 4 canaux et 3 sorties. Le chargement strict échoue.
- `fusion_config.json` contient des variables cliniques/one-hot MGMT et `logit_cnn`, ainsi que `auc_A_tcga`, `auc_B_ucsf`, `w_A` et `w_B`; ce fichier n’est pas une configuration suffisante pour charger le classifieur absent.
- `results_final.csv` exporte AUC test/F1 : CNN 0,915/0,849; clinique 0,908/0,854; fusion clinique + CNN 0,934/0,883; clinique + features IRM + CNN 0,942/0,892. `results_ml.csv` exporte notamment AUC test/F1 pour clinique + IRM + LR 0,934/0,879, RF 0,938/0,824, XGB 0,930/0,884. Données et protocole d’évaluation originaux absents; ces nombres ne sont pas des performances de l’application.
- Compatibilité application : NON VALIDÉE. Aucun volume n’est inféré ou converti.

### Biomarqueurs TCGA

- Artefacts présents : `idh_model.joblib`, `mgmt_model.joblib`, `grade_model.joblib`, encodeurs correspondants, `selected_features.json`, `custom_transformers.py`, métriques et fichiers de dépendances.
- `metadata.json` donne seed 42, 100 features, validation croisée 5 folds et modèles sélectionnés LogisticRegression pour IDH/MGMT, RandomForest pour GRADE. `selected_features.json` contient 100 colonnes par cible.
- `custom_transformers.py` documente la suppression de profils de colonnes identiques, l’imputation médiane, la suppression des variables constantes et SelectKBest ANOVA. Aucun artefact de ces transformations n’est listé comme exporté. Le service d’inférence existant sélectionne les 100 colonnes sauvegardées et n’impute aucune valeur.
- Métriques sauvegardées dans `final_metrics.json` (évaluation finale unique selon `metadata.json`) : IDH AUC 0,9476, accuracy 0,9497, F1 macro 0,9492; MGMT AUC 0,8356, accuracy 0,7987, F1 macro 0,7838; GRADE AUC 0,7681, accuracy 0,6301, F1 macro 0,5132. Données et protocole exacts absents, chiffres non recalculés.
- Application : service `tcga_predict` et contrat de colonnes branchés à la page Analyser; résultat enregistré dans SQLite et export JSON lorsqu’une inférence aboutit. Le venv vérifié n’a pas `joblib` ni `sklearn`, donc une inférence réelle TCGA n’a pas pu être exécutée dans cet environnement. Le message d’installation et un modèle CSV vide à en-têtes exacts sont disponibles dans l’interface.

## 5. Backend et fonctionnalités d’application

- Authentification : SQLite, `hashlib.pbkdf2_hmac('sha256', …, 240000)` avec sel aléatoire; doublons d’e-mail, nom d’utilisateur et CIN contrôlés. Connexion par e-mail, identifiant ou téléphone si renseigné.
- Profil : lecture, modification des champs autorisés, changement de mot de passe après vérification de l’ancien, suppression avec mot de passe et confirmation explicite. La suppression efface le compte et ses propres analyses; un test vérifie qu’un second compte et son historique restent intacts.
- Analyse/historique : migrations non destructives ajoutent identifiant d’examen, statut et nom de modèle. Les lectures sont filtrées par e-mail utilisateur. Les analyses et métriques ne sont jamais préremplies.
- Contact : `add_message` écrit dans SQLite; aucun envoi d’e-mail n’est configuré ou annoncé.
- Ollama : service Python `services/ollama.py`, modèle par défaut `qwen2.5:3b`, URL configurable. Au test local le modèle était présent et a répondu `OK` à une requête courte. L’interface publique/session ne fait pas de requête directe depuis le navigateur. Le contexte du chat dashboard est limité aux 24 derniers messages.
- MCP : `services/mcp_server.py` expose seulement l’outil en lecture `list_available_models`; le package optionnel `mcp` n’est pas installé, le serveur MCP n’a donc pas été lancé.
- Rapports : export JSON disponible pour une analyse TCGA réellement terminée ou une entrée historique. Aucun PDF ni visualisation de segmentation n’est généré.

## 6. Corrections livrées dans cette passe

- Dashboard utilisateur refait avec indicateurs issus de SQLite, accès rapide, activité récente et état des artefacts.
- Pages Analyse (TCGA avec colonnes exactes; IRM et fusion affichent leurs incompatibilités précises), Historique isolé, Profil/compte, Assistant et Contact.
- Service SQLite migré pour les informations d’historique; méthodes de profil, mot de passe et suppression ajoutées.
- Unicité du CIN, configuration de contact/réseaux via variables d’environnement et exemple `.env` sans URL officielle inventée.
- Rapport d’audit conservant les résultats source comme exports non reproductibles et séparant clairement ces valeurs de toute sortie de l’application.

## 7. Points encore incomplets / recommandations

1. Installer les dépendances du projet dans le venv avant de tester les artefacts TCGA : `python -m pip install -e .`; fournir ensuite un CSV autorisé aux 100 colonnes exactes, sans données fictives.
2. Obtenir pour IRM 2D et 3D le code d’architecture original, les configurations de normalisation/canal/tailles, le mapping des classes, et la fonction de post-traitement; valider strictement les checkpoints avant toute activation.
3. Documenter les versions/identifiants exacts BraTS, TCGA et UCSF, le nombre d’échantillons et leurs licences; conserver les données individuelles dans l’environnement autorisé.
4. Fournir un manifeste pseudonymisé et validé d’alignement des cohortes ainsi que le code d’entraînement/export de fusion avant d’activer cette fonctionnalité.
5. Les métriques exportées demandent le jeu de test et le protocole source pour reproduction indépendante; elles ne décrivent pas la performance de production.
6. Le bouton de réinitialisation de mot de passe par e-mail n’existe pas faute de service de courrier. Le changement de mot de passe avec vérification de l’ancien est disponible.
7. Three.js est chargé depuis un CDN dans l’iframe Hero. Le navigateur sandboxé a déjà bloqué ce CDN; le cerveau 3D peut rester invisible sans accès au CDN. Le fichier GLB local existe, mais Three.js n’est pas hébergé localement.

