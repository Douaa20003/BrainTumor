"""Inventory raw research datasets without counting model outputs as source data."""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from brain_tumor_ai.data.mri_dataset_testing import MAX_IMAGE_PIXELS
from brain_tumor_ai.services.dataset_registry import (
    DatasetRegistration,
    build_dataset_registry,
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
GENOMIC_EXTENSIONS = {
    ".csv", ".tsv", ".txt", ".maf", ".vcf",
    ".csv.gz", ".tsv.gz", ".txt.gz", ".maf.gz", ".vcf.gz",
}
TCGA_PATIENT = re.compile(
    r"(?i)(?:^|[^A-Z0-9])TCGA[-_]([A-Z0-9]{2})[-_]([A-Z0-9]{4})(?=$|[-_.])"
)
PATIENT_COLUMNS = {
    "patientid", "patient", "caseid", "casesubmitterid", "bcrpatientbarcode",
    "submitterid", "sampleid", "barcode", "tumorsamplebarcode",
}
GENERIC_PATIENT_COLUMNS = {"patientid", "patient", "caseid", "casesubmitterid"}
TARGET_COLUMNS = {
    "IDH": {"idh", "idh1", "idhstatus", "idhmutation", "idhmutant"},
    "MGMT": {"mgmt", "mgmtstatus", "mgmtmethylation", "mgmtpromotermethylation"},
    "GRADE": {"grade", "tumorgrade", "whograde", "histologicgrade"},
}
MODEL_OUTPUT_NAME = re.compile(
    r"(?i)(patients?_oof|cnn_probs|features_irm|labels_clean|predictions?|probabilities|"
    r"results?|metrics?|splits?|fusion|scores?)"
)


def _normalize_column(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _file_extension(path: Path) -> str:
    name = path.name.casefold()
    if name.endswith(".nii.gz"):
        return ".nii.gz"
    for extension in (".csv.gz", ".tsv.gz", ".txt.gz", ".maf.gz", ".vcf.gz"):
        if name.endswith(extension):
            return extension
    return path.suffix.casefold()


def _walk_files(root: Path, label: str) -> tuple[list[Path], list[str]]:
    errors: list[str] = []
    if not root.is_dir() or root.is_symlink():
        return [], [f"La source {label} est absente ou inaccessible."]

    files: list[Path] = []

    def on_error(_: OSError) -> None:
        errors.append(f"Un sous-dossier de la source {label} n'a pas pu être parcouru.")

    for current, directories, filenames in os.walk(root, onerror=on_error, followlinks=False):
        current_path = Path(current)
        directories[:] = sorted(
            name for name in directories
            if not name.startswith(".") and not (current_path / name).is_symlink()
        )
        for filename in filenames:
            path = current_path / filename
            if filename.startswith(".") or path.is_symlink():
                continue
            try:
                if path.is_file():
                    files.append(path)
            except OSError:
                errors.append(f"Un fichier de la source {label} n'a pas pu être examiné.")
    return sorted(files), errors


def _patient_id(text: str) -> str | None:
    match = TCGA_PATIENT.search(text)
    if not match:
        return None
    return f"TCGA-{match.group(1).upper()}-{match.group(2).upper()}"


def _is_mask(path: Path) -> bool:
    return bool(re.search(r"_mask$", path.stem, flags=re.IGNORECASE))


def _pair_key(path: Path, root: Path) -> tuple[str, str]:
    relative = path.relative_to(root)
    stem = re.sub(r"_mask$", "", relative.stem, flags=re.IGNORECASE)
    return str(relative.parent).casefold(), stem.casefold()


def _format_counts(paths: list[Path]) -> dict[str, int]:
    counts = Counter(_file_extension(path).lstrip(".").upper() for path in paths)
    return dict(sorted(counts.items()))


def _source_path_has(path: Path, root: Path, name: str) -> bool:
    try:
        parts = path.relative_to(root).parts[:-1]
    except ValueError:
        return False
    return any(
        name in token
        for part in parts
        for token in re.split(r"[^a-z0-9]+", part.casefold())
    )


def _csv_table_summary(path: Path, identifier_column: str | None = None) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        normalized_header = [_normalize_column(column) for column in header]
        identifier_index = (
            normalized_header.index(_normalize_column(identifier_column))
            if identifier_column is not None
            and _normalize_column(identifier_column) in normalized_header
            else None
        )
        identifiers: set[str] = set()
        rows = 0
        for row in reader:
            if not any(value.strip() for value in row):
                continue
            rows += 1
            if identifier_index is not None and identifier_index < len(row):
                value = row[identifier_index].strip()
                if value:
                    identifiers.add(value.casefold())
    return {
        "file": path.name,
        "path": str(path),
        "rows": rows,
        "columns": len(header),
        "identifier_column": identifier_column if identifier_index is not None else None,
        "unique_identifiers": len(identifiers) if identifier_index is not None else None,
    }


def _inventory_exports(registration: DatasetRegistration) -> dict[str, Any]:
    export_path = registration.exported_path
    try:
        files = sorted(
            path for path in export_path.iterdir()
            if path.is_file() and not path.name.startswith(".")
        ) if export_path.is_dir() else []
    except OSError as error:
        files = []
        inventory_error = f"Impossible de lire le répertoire d'exports : {error}"
    else:
        inventory_error = None

    tables = []
    for path in files:
        if path.suffix.casefold() != ".csv":
            continue
        try:
            tables.append(_csv_table_summary(path))
        except (OSError, UnicodeError, csv.Error) as error:
            tables.append({"file": path.name, "error": str(error)})

    patient_table = {
        "lgg_2d": ("patients_oof.csv", "tcga"),
        "mri_3d": ("labels_clean.csv", "ID"),
    }.get(registration.dataset_id)
    patient_records = None
    if patient_table is not None:
        patient_path = export_path / patient_table[0]
        if patient_path.is_file():
            try:
                patient_records = _csv_table_summary(patient_path, patient_table[1])
            except (OSError, UnicodeError, csv.Error) as error:
                patient_records = {"file": patient_path.name, "error": str(error)}

    feature_counts: dict[str, int] = {}
    feature_manifest = export_path / "selected_features.json"
    if feature_manifest.is_file():
        try:
            features = json.loads(feature_manifest.read_text(encoding="utf-8-sig"))
            if isinstance(features, dict):
                feature_counts = {
                    str(target): len(items)
                    for target, items in features.items()
                    if isinstance(items, list)
                }
        except (OSError, UnicodeError, json.JSONDecodeError):
            inventory_error = "Le manifeste de features exporté est illisible."

    checkpoint_extensions = {".pt", ".pth", ".ckpt", ".safetensors"}
    model_extensions = {".joblib", ".pkl", ".onnx", ".h5", ".hdf5", ".keras"}
    metadata_extensions = {".json", ".txt", ".py"}
    source_checkpoints = _matching_files(registration.checkpoint_path, checkpoint_extensions)
    return {
        "directory": str(export_path),
        "available": bool(files),
        "file_count": len(files),
        "tables": tables,
        "patient_records": patient_records,
        "exported_checkpoints": [
            path.name for path in files if path.suffix.casefold() in checkpoint_extensions
        ],
        "serialized_models": [
            path.name for path in files if path.suffix.casefold() in model_extensions
        ],
        "metadata_files": [
            path.name for path in files if path.suffix.casefold() in metadata_extensions
        ],
        "source_checkpoint_directory": str(registration.checkpoint_path),
        "source_checkpoints": [path.name for path in source_checkpoints],
        "selected_feature_counts": feature_counts,
        "error": inventory_error,
    }


def _matching_files(directory: Path, extensions: set[str]) -> list[Path]:
    if not directory.is_dir():
        return []
    try:
        return sorted(
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.casefold() in extensions
        )
    except OSError:
        return []


def _inspect_2d(
    paths: list[Path],
    *,
    source_scope: str,
    source_path: Path,
    metadata_path: Path | None,
) -> dict[str, Any]:
    image_paths = [path for path in paths if not _is_mask(path)]
    mask_paths = [path for path in paths if _is_mask(path)]
    errors: list[str] = []
    valid_images: list[Path] = []
    valid_masks: list[Path] = []
    image_dimensions: Counter[tuple[int, int]] = Counter()
    image_modes: Counter[str] = Counter()
    mask_dimensions: Counter[tuple[int, int]] = Counter()
    mask_modes: Counter[str] = Counter()

    try:
        from PIL import Image
    except ImportError:
        errors.append("Pillow est absent; les images 2D n'ont pas été validées.")
    else:
        for path in image_paths + mask_paths:
            target = valid_masks if _is_mask(path) else valid_images
            try:
                with Image.open(path) as image:
                    width, height = image.size
                    mode = image.mode
                    if width * height > MAX_IMAGE_PIXELS:
                        raise ValueError("limite de pixels dépassée")
                    image.verify()
                target.append(path)
                if _is_mask(path):
                    mask_dimensions[(width, height)] += 1
                    mask_modes[mode] += 1
                else:
                    image_dimensions[(width, height)] += 1
                    image_modes[mode] += 1
            except (OSError, ValueError, Image.DecompressionBombError):
                errors.append("Une image 2D est illisible ou dépasse la limite de pixels.")

    image_keys = Counter(_pair_key(path, source_path) for path in valid_images)
    mask_keys = Counter(_pair_key(path, source_path) for path in valid_masks)
    paired_keys = {
        key for key in image_keys.keys() & mask_keys.keys()
        if image_keys[key] == 1 and mask_keys[key] == 1
    }
    paired_images = sum(image_keys[key] for key in paired_keys)
    unpaired_images = len(valid_images) - paired_images
    unpaired_masks = len(valid_masks) - sum(mask_keys[key] for key in paired_keys)

    image_patient_ids = [_patient_id(path.stem) for path in valid_images]
    patient_ids = {patient_id for patient_id in image_patient_ids if patient_id is not None}
    patient_count_reliable = bool(valid_images) and all(
        patient_id is not None for patient_id in image_patient_ids
    )
    source_folder_confirmed = source_scope == "externe" or any(
        _source_path_has(path, source_path, "lgg") for path in paths
    )
    if not paths:
        status = "Non disponible"
        source = "Référence Kaggle; aucun fichier local détecté."
    elif errors or unpaired_images or unpaired_masks or (
        valid_images and not patient_count_reliable
    ):
        status = "Partiellement intégré"
        source = "Référence Kaggle; provenance des fichiers locaux non vérifiée."
    elif not source_folder_confirmed:
        status = "En attente de validation"
        source = "Référence Kaggle; nom du dossier/source locale non confirmé."
    elif source_scope == "externe":
        status = "Disponible (externe)"
        source = "Dataset LGG accessible à l'emplacement externe configuré; fichiers non déplacés."
    else:
        status = "Intégré"
        source = "Fichiers source détectés dans data/raw/lgg."

    detected = bool(paths)
    metadata = None
    if metadata_path is not None and metadata_path.is_file():
        try:
            metadata = _csv_table_summary(metadata_path, "Patient")
        except (OSError, UnicodeError, csv.Error) as error:
            errors.append(f"Le fichier de métadonnées LGG est illisible : {error}")
    return {
        "id": "lgg_2d",
        "name": "LGG MRI Segmentation",
        "modality": "IRM 2D",
        "detected": detected,
        "raw_available": detected,
        "raw_path": str(source_path),
        "raw_scope": source_scope if detected else "absent",
        "status": status,
        "source": source,
        "files": len(paths),
        "formats": _format_counts(paths),
        "images": len(valid_images) if detected else None,
        "masks": len(valid_masks) if detected else None,
        "paired_images": paired_images if detected else None,
        "unpaired_images": unpaired_images if detected else None,
        "unpaired_masks": unpaired_masks if detected else None,
        "patients": len(patient_ids) if patient_count_reliable else None,
        "identified_patients": len(patient_ids) if patient_ids else None,
        "patients_with_images": len(patient_ids) if patient_count_reliable else None,
        "image_dimensions": [
            {"shape": list(shape), "count": count}
            for shape, count in sorted(image_dimensions.items())
        ],
        "image_modes": dict(sorted(image_modes.items())),
        "mask_dimensions": [
            {"shape": list(shape), "count": count}
            for shape, count in sorted(mask_dimensions.items())
        ],
        "mask_modes": dict(sorted(mask_modes.items())),
        "metadata": metadata,
        "patient_note": (
            "Identifiants TCGA reconnus et dédupliqués."
            if patient_count_reliable else
            "Nombre complet indisponible : tous les noms d'images ne contiennent pas un identifiant patient reconnu."
        ),
        "errors": errors,
        "integration_scope": "Inventaire et inspection visuelle 2D; aucune inférence.",
        "_patient_ids": patient_ids,
        "_patients_reliable": patient_count_reliable,
        "_patient_scheme": "TCGA",
    }


def _inspect_3d(paths: list[Path]) -> dict[str, Any]:
    errors: list[str] = []
    dimensions: Counter[tuple[int, ...]] = Counter()
    valid_paths: list[Path] = []
    try:
        import nibabel as nib
    except ImportError:
        nib = None
        if paths:
            errors.append("nibabel est absent; les volumes n'ont pas pu être lus.")
    if nib is not None:
        for path in paths:
            try:
                image = nib.load(str(path), mmap=True)
                if len(image.shape) != 3:
                    errors.append("Un fichier NIfTI ne contient pas un volume 3D.")
                    continue
                valid_paths.append(path)
                dimensions[tuple(int(value) for value in image.shape)] += 1
            except (OSError, ValueError, nib.filebasedimages.ImageFileError):
                errors.append("Un en-tête NIfTI est illisible.")

    volume_patient_ids = [_patient_id(path.name) for path in valid_paths]
    patient_ids = {patient_id for patient_id in volume_patient_ids if patient_id is not None}
    patient_count_reliable = bool(valid_paths) and all(
        patient_id is not None for patient_id in volume_patient_ids
    )
    if not paths:
        status = "Non disponible"
        source = "Aucun volume NIfTI local détecté."
    elif errors:
        status = "Partiellement intégré"
        source = "Volumes locaux détectés; provenance non documentée."
    else:
        status = "En attente de validation"
        source = "Volumes NIfTI locaux; source et protocole d'acquisition non documentés."
    return {
        "id": "mri_3d",
        "name": "Dataset IRM 3D",
        "modality": "IRM 3D",
        "detected": bool(paths),
        "status": status,
        "source": source,
        "files": len(paths),
        "formats": _format_counts(paths),
        "volumes": len(valid_paths) if paths and nib is not None else None,
        "dimensions": [
            {"shape": list(shape), "count": count}
            for shape, count in sorted(dimensions.items())
        ],
        "patients": len(patient_ids) if patient_count_reliable else None,
        "identified_patients": len(patient_ids) if patient_ids else None,
        "patient_note": (
            "Identifiants TCGA reconnus et dédupliqués."
            if patient_count_reliable else
            "Nombre complet indisponible : les noms ne fournissent pas tous un identifiant patient reconnu."
        ),
        "errors": errors,
        "integration_scope": "Comptage des volumes et lecture des en-têtes; compatibilité modèle non déduite.",
        "_patient_ids": patient_ids,
        "_patients_reliable": patient_count_reliable,
        "_patient_scheme": "TCGA",
    }


def _table_extension(path: Path) -> str | None:
    extension = _file_extension(path)
    return extension if extension in GENOMIC_EXTENSIONS else None


def _open_table(path: Path):
    if path.name.casefold().endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    return path.open("r", encoding="utf-8-sig", newline="")


def _read_table_header(path: Path, extension: str) -> tuple[list[str], str]:
    with _open_table(path) as stream:
        sample = stream.read(8192)
        stream.seek(0)
        if extension.startswith((".tsv", ".maf", ".vcf")) or (
            extension.startswith(".txt") and "\t" in sample
        ):
            delimiter = "\t"
        elif extension.startswith(".txt"):
            delimiter = csv.Sniffer().sniff(sample, delimiters=",\t;").delimiter
        else:
            delimiter = ","
        header = next(csv.reader(stream, delimiter=delimiter), [])
    return [column.strip().lstrip("#") for column in header], delimiter


def _patient_from_cell(value: str, column: str) -> tuple[str | None, str | None]:
    value = value.strip()
    if not value:
        return None, None
    tcga_id = _patient_id(value)
    if tcga_id:
        return tcga_id, "TCGA"
    if column in GENERIC_PATIENT_COLUMNS:
        return value.casefold(), "dataset-specific"
    return None, None


def _scan_genomic_table(
    path: Path, delimiter: str
) -> tuple[set[str], bool, set[str], set[str], int]:
    patients: set[str] = set()
    schemes: set[str] = set()
    with _open_table(path) as stream:
        reader = csv.reader(stream, delimiter=delimiter)
        header = [column.strip().lstrip("#") for column in next(reader, [])]
        normalized = [_normalize_column(column) for column in header]
        id_indexes = [
            (index, column) for index, column in enumerate(normalized)
            if column in PATIENT_COLUMNS
        ]
        id_index = next(
            (index for index, column in id_indexes if column in GENERIC_PATIENT_COLUMNS),
            id_indexes[0][0] if id_indexes else None,
        )
        row_count = 0
        ids_complete = id_index is not None
        if id_index is not None:
            for row in reader:
                if not any(value.strip() for value in row):
                    continue
                row_count += 1
                value = row[id_index] if id_index < len(row) else ""
                patient, scheme = _patient_from_cell(value, normalized[id_index])
                if patient is None or scheme is None:
                    ids_complete = False
                    continue
                patients.add(patient)
                schemes.add(scheme)
        else:
            row_count = sum(1 for row in reader if any(value.strip() for value in row))

    targets = {
        label for label, aliases in TARGET_COLUMNS.items()
        if any(column in aliases for column in normalized)
    }
    variables = {
        column for column in normalized
        if column and column not in PATIENT_COLUMNS
    }
    reliable = bool(row_count) and ids_complete and len(schemes) == 1
    return patients, reliable, variables, targets, row_count


def _inspect_genomics(files: list[Path], raw_root: Path) -> dict[str, Any]:
    candidate_paths: list[Path] = []
    formats: Counter[str] = Counter()
    patient_ids: set[str] = set()
    schemes: set[str] = set()
    variables: set[str] = set()
    data_types: set[str] = set()
    errors: list[str] = []
    any_patient_ids_incomplete = False

    for path in files:
        extension = _table_extension(path)
        if extension is None or MODEL_OUTPUT_NAME.search(path.name):
            continue
        in_tcga_directory = _source_path_has(path, raw_root, "tcga")
        if extension in {".vcf", ".vcf.gz", ".maf", ".maf.gz"}:
            if in_tcga_directory:
                candidate_paths.append(path)
                formats[extension.lstrip(".").upper()] += 1
                errors.append("Un fichier VCF/MAF a été détecté; son schéma n'est pas interprété.")
            continue
        try:
            header, delimiter = _read_table_header(path, extension)
            normalized = {_normalize_column(column) for column in header}
        except (OSError, UnicodeError, csv.Error, EOFError):
            if in_tcga_directory:
                candidate_paths.append(path)
                formats[_file_extension(path).lstrip(".").upper()] += 1
                errors.append("Un fichier génomique local n'a pas pu être lu.")
            continue

        has_target_column = any(
            column in aliases
            for column in normalized
            for aliases in TARGET_COLUMNS.values()
        )
        has_tcga_barcode = bool(normalized & {"bcrpatientbarcode", "casesubmitterid"})
        if not (in_tcga_directory or has_tcga_barcode or has_target_column):
            continue
        candidate_paths.append(path)
        formats[_file_extension(path).lstrip(".").upper()] += 1
        try:
            patients, reliable, file_variables, file_targets, _ = _scan_genomic_table(
                path, delimiter
            )
            patient_ids.update(patients)
            variables.update(file_variables)
            data_types.update(file_targets)
            if not reliable:
                any_patient_ids_incomplete = True
            else:
                schemes.update(
                    "TCGA" if patient.startswith("TCGA-") else "dataset-specific"
                    for patient in patients
                )
        except (OSError, UnicodeError, csv.Error, EOFError, gzip.BadGzipFile):
            errors.append("Un fichier génomique local contient une structure illisible.")

    file_count = len(candidate_paths)
    patient_count_reliable = (
        file_count > 0
        and not errors
        and not any_patient_ids_incomplete
        and bool(patient_ids)
        and len(schemes) == 1
    )
    source_confirmed = any(_source_path_has(path, raw_root, "tcga") for path in candidate_paths)
    if not file_count:
        status = "Non disponible"
        source = "Aucun fichier génomique brut TCGA détecté."
    elif errors:
        status = "Partiellement intégré"
        source = "Fichiers tabulaires locaux détectés; certains n'ont pas pu être lus."
    elif not patient_count_reliable or not source_confirmed:
        status = "En attente de validation"
        source = (
            "Fichiers compatibles détectés; provenance TCGA locale non confirmée."
            if not source_confirmed else
            "Fichiers TCGA bruts détectés; identifiants patients incomplets."
        )
    else:
        status = "Intégré"
        source = "Fichiers bruts sous data/raw/tcga; source d'origine non documentée."
    return {
        "id": "tcga_genomics",
        "name": "Dataset génomique TCGA",
        "modality": "Génomique",
        "detected": file_count > 0,
        "status": status,
        "source": source,
        "files": file_count,
        "formats": dict(sorted(formats.items())),
        "patients": len(patient_ids) if patient_count_reliable else None,
        "identified_patients": len(patient_ids) if patient_ids else None,
        "variables": len(variables) if file_count else None,
        "data_types": sorted(data_types),
        "patient_note": (
            "Identifiants patients reconnus et dédupliqués."
            if patient_count_reliable else
            "Nombre complet indisponible : identifiants de patients absents ou incomplets."
        ),
        "errors": errors,
        "integration_scope": "Inventaire des fichiers bruts; exports de modèles et prédictions exclus.",
        "_patient_ids": patient_ids,
        "_patients_reliable": patient_count_reliable,
        "_patient_scheme": next(iter(schemes)) if len(schemes) == 1 else None,
        "_source_files": set(candidate_paths),
    }


def _public_dataset(dataset: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in dataset.items() if not key.startswith("_")}


def collect_dataset_statistics(project_root: str | Path) -> dict[str, Any]:
    """Collect raw-source statistics separately from derived exports and model files."""
    root = Path(project_root).expanduser().resolve()
    registry = build_dataset_registry(root)
    raw_root = root / "data" / "raw"
    files, scan_errors = _walk_files(raw_root, "data/raw")

    lgg_registration = registry["lgg_2d"]
    external_lgg = lgg_registration.external_raw_path
    lgg_scope = "projet"
    lgg_source_path = raw_root
    lgg_metadata_path: Path | None = None
    lgg_files = files
    if external_lgg is not None:
        external_lgg = external_lgg.expanduser()
        if external_lgg.is_dir():
            lgg_files, external_errors = _walk_files(external_lgg, "dataset LGG externe")
            scan_errors.extend(external_errors)
            lgg_scope = "externe"
            lgg_source_path = external_lgg
            metadata_candidate = external_lgg / "data.csv"
            lgg_metadata_path = metadata_candidate if metadata_candidate.is_file() else None
        elif not any(_source_path_has(path, raw_root, "lgg") for path in files):
            scan_errors.append(
                f"Le chemin LGG configuré est absent ou inaccessible : {external_lgg}"
            )

    images_2d = [
        path for path in lgg_files
        if _file_extension(path) in IMAGE_EXTENSIONS
        and (lgg_scope == "externe" or _source_path_has(path, raw_root, "lgg") or _patient_id(path.name))
    ]
    nifti_files = [
        path for path in files
        if _file_extension(path) in {".nii", ".nii.gz"}
    ]
    genomic_candidates = [
        path for path in files
        if _table_extension(path) is not None
    ]

    if lgg_metadata_path is None and lgg_scope == "projet":
        lgg_metadata_path = next(
            (path for path in lgg_files if path.name.casefold() == "data.csv"),
            None,
        )
    lgg = _inspect_2d(
        images_2d,
        source_scope=lgg_scope,
        source_path=lgg_source_path,
        metadata_path=lgg_metadata_path,
    )
    mri_3d = _inspect_3d(nifti_files)
    tcga = _inspect_genomics(genomic_candidates, raw_root)
    for dataset, registration in zip(
        (lgg, mri_3d, tcga),
        (registry["lgg_2d"], registry["mri_3d"], registry["tcga_genomics"]),
    ):
        dataset["inference_status"] = registration.inference_status
        dataset["exports"] = _inventory_exports(registration)
        if dataset["id"] != "lgg_2d":
            dataset["raw_available"] = dataset["detected"]
            dataset["raw_path"] = str(raw_root)
            dataset["raw_scope"] = "projet" if dataset["detected"] else "absent"

    datasets = [lgg, mri_3d, tcga]
    classified_files = set(images_2d) | set(nifti_files) | tcga["_source_files"]
    unclassified_files = len(set(files) - classified_files)
    detected = [dataset for dataset in datasets if dataset["detected"]]

    unique_patients: int | None = None
    patient_note = "Patients non disponibles : aucun fichier brut détecté."
    if detected and all(dataset["_patients_reliable"] for dataset in detected):
        schemes = {dataset["_patient_scheme"] for dataset in detected}
        if len(detected) == 1 or schemes == {"TCGA"}:
            patient_ids = set().union(*(dataset["_patient_ids"] for dataset in detected))
            unique_patients = len(patient_ids)
            patient_note = (
                "Déduplication effectuée uniquement entre identifiants TCGA normalisés "
                "ou dans un seul dataset détecté."
            )
        else:
            patient_note = (
                "Cohortes non additionnées : leurs identifiants ne permettent pas "
                "de vérifier les recoupements."
            )
    elif detected:
        patient_note = (
            "Total global non calculé : au moins un dataset détecté ne fournit pas "
            "d'identifiants patients complets."
        )

    totals = {
        "datasets_detected": len(detected),
        "unique_patients": unique_patients,
        "unique_patients_note": patient_note,
        "images_2d": lgg["images"] if lgg["detected"] else None,
        "volumes_3d": mri_3d["volumes"] if mri_3d["detected"] else None,
        "genomic_files": tcga["files"] if tcga["detected"] else None,
        "modalities_available": len(detected),
    }
    return {
        "scanned_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "raw_root_exists": raw_root.is_dir(),
        "scan_errors": scan_errors,
        "unclassified_files": unclassified_files,
        "totals": totals,
        "datasets": [_public_dataset(dataset) for dataset in datasets],
        "excluded_sources": (
            "Les répertoires models/ sont exclus des statistiques de données brutes. "
            "Leurs exports dérivés et checkpoints sont inventoriés séparément."
        ),
    }
