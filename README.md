# BRAIN COUNCIL AI

Prototype Streamlit d'aide à l'analyse de données de recherche. Ne constitue pas un dispositif médical.

## Démarrage

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
streamlit run app/streamlit_app.py
```

Les données SQLite sont créées dans `data/brain_council.sqlite3` (modifiable via `BRAIN_COUNCIL_DB`). Ollama facultatif : définir `OLLAMA_URL` et `OLLAMA_MODEL`, puis démarrer Ollama localement. MCP facultatif : `pip install -e ".[mcp]"`, puis `python -m brain_tumor_ai.services.mcp_server` avec `PYTHONPATH=src`.

## Dashboard

Le dashboard affiche les conversations et analyses enregistrées dans SQLite. Les comptes actifs et les agrégats globaux sont réservés aux administrateurs; les autres comptes ne voient que leurs propres indicateurs. La plateforme ne stocke pas de bibliothèque de documents : cette statistique reste donc indisponible, et les graphiques de répartition n'incluent que les conversations et analyses réellement enregistrées.

La section **Datasets de recherche** inventorie uniquement les données brutes locales sous `data/raw` (LGG 2D, NIfTI 3D et tables génomiques TCGA). Les fichiers inconnus restent non classifiés; les checkpoints, CSV de résultats, probabilités OOF et features exportées sous `models/` ne sont pas comptés comme datasets. Les patients ne sont agrégés entre cohortes que lorsque leurs identifiants TCGA sont complets et comparables. Utilisez **Actualiser** après avoir ajouté ou retiré des fichiers. Les indicateurs d'analyses, classes et historique proviennent uniquement des sorties d'inférence enregistrées; les inspections visuelles de fichiers ne sont pas comptées comme des prédictions.

## Modèles

Les artefacts copiés sont dans `models/`. TCGA accepte un CSV doté des noms de colonnes exacts des 100 caractéristiques du modèle choisi; les features manquantes entraînent une erreur. Les prédictions IRM restent désactivées dans l’interface jusqu’à validation de l’architecture et du preprocessing de checkpoints. Les fichiers de performance exportés décrivent les évaluations d’origine et ne sont pas recalculés ici.

## MRI Dataset Testing

Après connexion, ouvrez **MRI Dataset Testing** dans la navigation latérale. Déclarez la modalité avant l'inspection : le format d'une image ou d'un fichier NIfTI ne permet pas de confirmer qu'il s'agit d'une IRM. Importez PNG/JPEG/TIFF individuellement ou dans un ZIP; les masques finissant par `_mask` sont associés par nom relatif. Pour la 3D, importez des fichiers NIfTI `.nii`/`.nii.gz` ou un ZIP, puis choisissez le plan et la coupe à afficher. La taille cumulée acceptée est limitée à 512 Mio; les archives sont vérifiées sans extraction sur disque.

La page affiche les aperçus, métadonnées, associations et un rapport indiquant explicitement les éléments indisponibles. Les fichiers sont conservés en mémoire de session uniquement; **Effacer l'historique et les aperçus** réinitialise également les imports. Des checkpoints expérimentaux existent, mais le classifieur exact, le prétraitement, les règles de coupe/canaux, l'agrégation des folds et les mappings complets des classes ne sont pas validés; le runtime de l'application ne contient pas PyTorch. Aucune prédiction, segmentation ou localisation n'est donc générée. Vérification des tests : `python -m pytest -q tests/test_mri_dataset_testing.py`.

## Patient Upload

Après connexion, **Patient Upload** permet de créer ou reprendre un dossier patient associé au compte connecté et d'ajouter un examen IRM 2D PNG/JPG/JPEG. Chaque image est décodée et vérifiée avant enregistrement, limitée à 25 Mio et stockée comme BLOB SQLite avec son SHA-256; chaque nouvel import crée un nouvel examen et conserve les informations patient telles qu'elles étaient à cette date. Les dossiers et images ne sont accessibles qu'au même compte et sont supprimés avec celui-ci. NIfTI et ZIP restent désactivés sur cette page.

Le bouton **ANALYZE MRI** enregistre le patient et son examen, puis ouvre le rapport associé. Le rapport affiche l'image sauvegardée et l'état réel du modèle; il indique **ANALYSIS INCONCLUSIVE** sans classe, confiance ni probabilités tant que l'architecture du checkpoint, le prétraitement et le mapping des classes ne sont pas validés. Grad-CAM et segmentation restent indisponibles sans modèles compatibles. La page **MRI Dataset Testing** demeure disponible séparément pour l'inspection technique de fichiers en mémoire de session.
