"""In-memory MRI upload inspection and visualization helpers.

This module inspects image headers and volumes only. It does not preprocess data
for model inference, load checkpoints, train models, or make predictions.
"""

from __future__ import annotations

import gzip
import io
import json
import re
import stat
import zipfile
import zlib
from pathlib import PurePosixPath
from typing import Any

import numpy as np

MAX_UPLOAD_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 10_000
MAX_ARCHIVE_UNCOMPRESSED_BYTES = 512 * 1024 * 1024
MAX_IMAGE_PIXELS = 100_000_000
MAX_VOLUME_VOXELS = 128_000_000
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
NIFTI_EXTENSIONS = (".nii", ".nii.gz")
CHECKPOINT_EXTENSIONS = {".pt", ".pth", ".ckpt", ".safetensors"}


class MRIFileError(ValueError):
    """A medical upload is malformed, unsafe, or outside configured limits."""


def _check_upload_size(name: str, data: bytes) -> None:
    if len(data) > MAX_UPLOAD_BYTES:
        raise MRIFileError(f"{name}: limite de 512 Mio dépassée.")


def _read_zip_entry(
    archive: zipfile.ZipFile, entry: zipfile.ZipInfo, limit: int, name: str
) -> bytes:
    if entry.file_size > limit:
        raise MRIFileError(f"Membre trop volumineux: {name[:120]}")
    payload = bytearray()
    try:
        with archive.open(entry) as stream:
            while True:
                chunk = stream.read(min(1024 * 1024, limit - len(payload) + 1))
                if not chunk:
                    break
                payload.extend(chunk)
                if len(payload) > limit:
                    raise MRIFileError(f"Taille décompressée réelle supérieure à la limite: {name[:120]}")
    except MRIFileError:
        raise
    except (OSError, RuntimeError, NotImplementedError, EOFError, zipfile.BadZipFile) as exc:
        raise MRIFileError(f"Impossible de lire {name[:120]}: {exc}") from exc
    return bytes(payload)


def inspect_zip(data: bytes, name: str) -> list[tuple[str, bytes]]:
    """Validate and read supported members without extracting to the filesystem."""
    _check_upload_size(name, data)
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except (zipfile.BadZipFile, OSError) as exc:
        raise MRIFileError(f"Archive ZIP invalide: {exc}") from exc
    selected: list[tuple[str, bytes]] = []
    with archive:
        entries = archive.infolist()
        if len(entries) > MAX_ARCHIVE_MEMBERS:
            raise MRIFileError(f"Archive limitée à {MAX_ARCHIVE_MEMBERS} entrées.")
        if sum(entry.file_size for entry in entries) > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
            raise MRIFileError("Taille décompressée annoncée supérieure à 512 Mio.")
        seen: set[str] = set()
        uncompressed_total = 0
        for entry in entries:
            raw_name = entry.filename
            safe_name = raw_name.replace("\\", "/")
            path = PurePosixPath(safe_name)
            mode = (entry.external_attr >> 16) & 0xFFFF
            if path.is_absolute() or ".." in path.parts or re.match(r"^[A-Za-z]:", raw_name):
                raise MRIFileError(f"Chemin dangereux dans le ZIP: {raw_name[:120]}")
            if stat.S_ISLNK(mode):
                raise MRIFileError(f"Lien symbolique interdit dans le ZIP: {raw_name[:120]}")
            if entry.is_dir():
                continue
            if entry.file_size > MAX_UPLOAD_BYTES:
                raise MRIFileError(f"Membre trop volumineux: {raw_name[:120]}")
            suffix = ".nii.gz" if safe_name.casefold().endswith(".nii.gz") else path.suffix.casefold()
            if suffix not in IMAGE_EXTENSIONS and suffix not in NIFTI_EXTENSIONS:
                continue
            if safe_name.casefold() in seen:
                raise MRIFileError(f"Nom de fichier dupliqué dans le ZIP: {raw_name[:120]}")
            seen.add(safe_name.casefold())
            remaining = MAX_ARCHIVE_UNCOMPRESSED_BYTES - uncompressed_total
            payload = _read_zip_entry(archive, entry, remaining, raw_name)
            uncompressed_total += len(payload)
            selected.append((safe_name, payload))
    return selected


def collect_2d_uploads(files: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
    if sum(len(data) for _, data in files) > MAX_UPLOAD_BYTES:
        raise MRIFileError("Taille totale des imports 2D supérieure à 512 Mio.")
    collected: list[tuple[str, bytes]] = []
    collected_bytes = 0
    for name, data in files:
        _check_upload_size(name, data)
        if name.casefold().endswith(".zip"):
            additions = inspect_zip(data, name)
        elif PurePosixPath(name).suffix.casefold() in IMAGE_EXTENSIONS:
            additions = [(name, data)]
        else:
            raise MRIFileError(f"Format 2D non pris en charge: {name}.")
        added_bytes = sum(len(member_data) for _, member_data in additions)
        if collected_bytes + added_bytes > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
            raise MRIFileError("Taille cumulée des fichiers 2D inspectés supérieure à la limite autorisée.")
        collected.extend(additions)
        collected_bytes += added_bytes
    return collected


def inspect_2d_images(files: list[tuple[str, bytes]]) -> dict[str, Any]:
    """Inspect 2D image/mask dimensions and pair matching names exactly."""
    from PIL import Image

    collected = collect_2d_uploads(files)
    if not collected:
        raise MRIFileError("Aucune image prise en charge trouvée.")
    records: list[dict[str, Any]] = []
    file_keys: set[tuple[str, str]] = set()
    for name, data in collected:
        try:
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                image_format = str(image.format or PurePosixPath(name).suffix.lstrip(".")).upper()
                mode = image.mode
                channels = len(image.getbands())
                if width * height > MAX_IMAGE_PIXELS:
                    raise MRIFileError(f"Image trop grande: {name}.")
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                is_mask = bool(re.search(r"_mask$", PurePosixPath(name).stem, re.IGNORECASE))
                stem = PurePosixPath(name).stem
                parent = str(PurePosixPath(name).parent).casefold()
                file_key = (parent, PurePosixPath(name).name.casefold())
                if file_key in file_keys:
                    raise MRIFileError(f"Nom relatif ambigu ou dupliqué: {name}.")
                file_keys.add(file_key)
                if is_mask:
                    stem = re.sub(r"_mask$", "", stem, flags=re.IGNORECASE)
                key = (parent, stem.casefold())
                records.append({
                    "name": name, "data": data, "width": int(width), "height": int(height),
                    "format": image_format, "mode": mode, "channels": int(channels), "is_mask": is_mask,
                    "pair_key": key, "validation": "Masque décodable" if is_mask else "Image décodable",
                })
        except MRIFileError:
            raise
        except Exception as exc:
            raise MRIFileError(f"Image illisible ({name}): {exc}") from exc

    images = [item for item in records if not item["is_mask"]]
    masks = [item for item in records if item["is_mask"]]
    image_keys = [item["pair_key"] for item in images]
    mask_keys = [item["pair_key"] for item in masks]
    if len(set(image_keys)) != len(image_keys) or len(set(mask_keys)) != len(mask_keys):
        raise MRIFileError("Plusieurs images ou masques partagent le même nom de base; association ambiguë.")
    mask_by_key = {item["pair_key"]: item for item in masks}
    pairs: list[dict[str, Any]] = []
    paired_masks: set[str] = set()
    for image in images:
        candidate = mask_by_key.get(image["pair_key"])
        if candidate:
            dimensions_match = (
                image["width"] == candidate["width"] and image["height"] == candidate["height"]
            )
            pairs.append({"image": image, "mask": candidate, "dimensions_match": dimensions_match})
            paired_masks.add(candidate["name"])
    return {
        "images": images, "masks": masks, "pairs": pairs,
        "unpaired_images": [item["name"] for item in images if not any(pair["image"]["name"] == item["name"] for pair in pairs)],
        "unpaired_masks": [item["name"] for item in masks if item["name"] not in paired_masks],
        "stats": {"images": len(images), "masks": len(masks), "paired": len(pairs),
                  "unpaired_images": len(images) - len(pairs), "unpaired_masks": len(masks) - len(paired_masks),
                  "dimension_mismatch": sum(not pair["dimensions_match"] for pair in pairs)},
    }


def _nifti_bytes(data: bytes, name: str, max_payload_bytes: int = MAX_UPLOAD_BYTES):
    try:
        import nibabel as nib
    except ImportError as exc:
        raise MRIFileError("nibabel est requis pour inspecter les fichiers NIfTI.") from exc
    limit = min(MAX_UPLOAD_BYTES, max_payload_bytes)
    if name.casefold().endswith(".nii.gz"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as stream:
                payload = stream.read(limit + 1)
        except (OSError, EOFError, zlib.error) as exc:
            raise MRIFileError(f"Archive gzip NIfTI invalide ({name}): {exc}") from exc
        if len(payload) > limit:
            raise MRIFileError(f"{name}: volume décompressé supérieur à la limite autorisée.")
    else:
        payload = data
        if len(payload) > limit:
            raise MRIFileError(f"{name}: volume supérieur à la limite cumulée autorisée.")
    try:
        image = nib.Nifti1Image.from_bytes(payload)
    except Exception as exc:
        raise MRIFileError(f"En-tête NIfTI illisible ({name}): {exc}") from exc
    if len(image.shape) != 3:
        raise MRIFileError(f"{name}: volume 3D attendu, dimensions reçues {image.shape}.")
    if int(np.prod(image.shape)) > MAX_VOLUME_VOXELS:
        raise MRIFileError(f"{name}: volume supérieur à la limite de {MAX_VOLUME_VOXELS} voxels.")
    return image, len(payload)


def collect_3d_uploads(files: list[tuple[str, bytes]]) -> list[tuple[str, bytes]]:
    if sum(len(data) for _, data in files) > MAX_UPLOAD_BYTES:
        raise MRIFileError("Taille totale des imports 3D supérieure à 512 Mio.")
    collected: list[tuple[str, bytes]] = []
    collected_bytes = 0
    for name, data in files:
        _check_upload_size(name, data)
        if name.casefold().endswith(".zip"):
            members = inspect_zip(data, name)
            additions = [(member_name, member_data) for member_name, member_data in members
                         if member_name.casefold().endswith(NIFTI_EXTENSIONS)]
        elif name.casefold().endswith(NIFTI_EXTENSIONS):
            additions = [(name, data)]
        else:
            raise MRIFileError(f"Format 3D non pris en charge: {name}.")
        added_bytes = sum(len(member_data) for _, member_data in additions)
        if collected_bytes + added_bytes > MAX_ARCHIVE_UNCOMPRESSED_BYTES:
            raise MRIFileError("Taille cumulée des volumes 3D inspectés supérieure à la limite autorisée.")
        collected.extend(additions)
        collected_bytes += added_bytes
    return collected


def inspect_3d_volumes(files: list[tuple[str, bytes]]) -> dict[str, Any]:
    """Read NIfTI metadata and voxel data for viewing; no model preprocessing."""
    import nibabel as nib

    collected = collect_3d_uploads(files)
    if not collected:
        raise MRIFileError("Aucun fichier NIfTI .nii/.nii.gz trouvé.")
    volumes: list[dict[str, Any]] = []
    errors: list[str] = []
    uncompressed_bytes = 0
    total_voxels = 0
    for name, data in collected:
        try:
            remaining_bytes = MAX_ARCHIVE_UNCOMPRESSED_BYTES - uncompressed_bytes
            image, payload_bytes = _nifti_bytes(data, name, remaining_bytes)
            voxel_count = int(np.prod(image.shape))
            if total_voxels + voxel_count > MAX_VOLUME_VOXELS:
                raise MRIFileError(
                    f"{name}: la taille cumulée des volumes dépasse {MAX_VOLUME_VOXELS} voxels."
                )
            canonical = nib.as_closest_canonical(image)
            values = np.asarray(canonical.dataobj, dtype=np.float32)
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                raise MRIFileError(f"{name}: aucune valeur voxel finie.")
            volumes.append({
                "name": name, "data": values, "shape": tuple(int(x) for x in image.shape),
                "canonical_shape": tuple(int(x) for x in values.shape),
                "spacing": tuple(float(x) for x in image.header.get_zooms()[:3]),
                "spacing_unit": image.header.get_xyzt_units()[0] or "unknown",
                "orientation": tuple(nib.aff2axcodes(image.affine)),
                "minimum": float(finite.min()), "maximum": float(finite.max()),
                "canonical_spacing": tuple(float(x) for x in canonical.header.get_zooms()[:3]),
                "canonical_spacing_unit": canonical.header.get_xyzt_units()[0] or "unknown",
                "finite_voxels": int(finite.size), "validation": "Entête NIfTI valide · volume 3D",
            })
            uncompressed_bytes += payload_bytes
            total_voxels += voxel_count
        except MRIFileError as exc:
            errors.append(str(exc))
        except (OSError, ValueError, EOFError, zlib.error) as exc:
            errors.append(f"Volume NIfTI illisible ({name}): {exc}")
    if not volumes and errors:
        raise MRIFileError("; ".join(errors))
    return {"volumes": volumes, "errors": errors}


def plane_axis(plane: str) -> int:
    axes = {"Axial": 2, "Coronal": 1, "Sagittal": 0}
    try:
        return axes[plane]
    except KeyError as exc:
        raise MRIFileError(f"Plan inconnu: {plane}.") from exc


def slice_count(volume: np.ndarray, plane: str) -> int:
    axis = plane_axis(plane)
    if volume.ndim != 3:
        raise MRIFileError("Le visualiseur attend un volume 3D.")
    return int(volume.shape[axis])


def volume_slice(volume: np.ndarray, plane: str, index: int) -> np.ndarray:
    axis = plane_axis(plane)
    count = slice_count(volume, plane)
    if not 0 <= index < count:
        raise MRIFileError(f"Index de coupe {index} hors limites (0–{count - 1}).")
    if axis == 2:
        result = volume[:, :, index]
    elif axis == 1:
        result = volume[:, index, :]
    else:
        result = volume[index, :, :]
    return np.rot90(np.asarray(result))


def slice_to_uint8(image: np.ndarray) -> np.ndarray:
    finite = np.asarray(image, dtype=np.float32)
    valid = finite[np.isfinite(finite)]
    if valid.size == 0:
        return np.zeros(finite.shape, dtype=np.uint8)
    low, high = np.percentile(valid, (0.5, 99.5))
    if not high > low:
        high = low + 1
    scaled = np.clip((finite - low) / (high - low), 0, 1)
    scaled[~np.isfinite(scaled)] = 0
    return (scaled * 255).astype(np.uint8)


def model_compatibility(project_root: str) -> dict[str, dict[str, Any]]:
    """Describe known artifact contracts; never load weights or permit inference."""
    import importlib.metadata
    import importlib.util
    from pathlib import Path

    root = Path(project_root)
    torch_available = importlib.util.find_spec("torch") is not None
    torchvision_available = importlib.util.find_spec("torchvision") is not None
    monai_available = importlib.util.find_spec("monai") is not None
    two_d = root / "models" / "checkpoints" / "irm_2d"
    three_d = root / "models" / "checkpoints" / "irm_3d"

    def read_config(path: Path) -> tuple[dict[str, Any], str | None]:
        if not path.is_file():
            return {}, f"Configuration absente : {path.name}."
        try:
            config = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            return {}, f"Configuration illisible ({path.name}) : {exc}."
        if not isinstance(config, dict):
            return {}, f"Configuration invalide ({path.name}) : un objet JSON était attendu."
        return config, None

    def checkpoints(directory: Path) -> list[Path]:
        if not directory.is_dir():
            return []
        return sorted(
            (path for path in directory.iterdir()
             if path.is_file() and path.suffix.casefold() in CHECKPOINT_EXTENSIONS),
            key=lambda path: path.name.casefold(),
        )

    def artifact_directory(path: Path, label: str) -> dict[str, Any]:
        present = path.is_dir()
        try:
            files = sorted(item.name for item in path.iterdir() if item.is_file()) if present else []
        except OSError as exc:
            return {"label": label, "present": present, "files": [], "error": str(exc)}
        return {"label": label, "present": present, "files": files, "error": None}

    def audit_requirements(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {"file": None, "packages": [], "error": f"Fichier de versions absent : {path.name}."}
        packages = []
        try:
            lines = path.read_text(encoding="utf-8-sig").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            return {"file": path.name, "packages": [], "error": f"Fichier de versions illisible : {exc}."}
        for line in lines:
            requirement = line.strip()
            package, separator, expected = requirement.partition("==")
            if not separator or not package or not expected:
                continue
            try:
                actual = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                actual = None
            packages.append(
                {
                    "package": package,
                    "expected": expected,
                    "actual": actual,
                    "compatible": actual == expected,
                }
            )
        return {"file": path.name, "packages": packages, "error": None}

    found2d = checkpoints(two_d)
    found3d = checkpoints(three_d)
    exported_2d = root / "models" / "exported" / "mri_2d"
    exported_3d = root / "models" / "exported" / "mri_3d"
    exported_irm = root / "models" / "exported" / "irm"
    requirements2d = audit_requirements(two_d / "requirements_irm.txt")
    requirements3d = audit_requirements(three_d / "requirements_irm.txt")
    config2d, config2d_error = read_config(two_d / "fusion2d_config.json")
    config3d, config3d_error = read_config(three_d / "config_irm.json")
    configured_2d_size = config2d.get("img_size")
    known_2d_size = (
        f"Taille déclarée dans fusion2d_config.json : {configured_2d_size} × {configured_2d_size}."
        if isinstance(configured_2d_size, int) and not isinstance(configured_2d_size, bool)
        else "Taille d'entrée non déclarée dans la configuration."
    )
    configured_grade_mapping = config2d.get("grade_1_is")
    known_grade_mapping = (
        f"Mapping partiel déclaré : indice 1 → {configured_grade_mapping}; le mapping complet des classes est absent."
        if isinstance(configured_grade_mapping, str) and configured_grade_mapping.strip()
        else "Mapping complet des classes absent."
    )
    configured_modalities = config3d.get("mods")
    known_3d_modalities = (
        "Modalités déclarées dans config_irm.json : " + ", ".join(configured_modalities) + "."
        if isinstance(configured_modalities, list)
        and all(isinstance(item, str) for item in configured_modalities)
        else "Ordre et nombre de modalités d'entrée non déclarés."
    )
    configured_3d_size = config3d.get("size")
    known_3d_size = (
        f"Taille déclarée dans config_irm.json : {configured_3d_size}."
        if isinstance(configured_3d_size, int) and not isinstance(configured_3d_size, bool)
        else "Taille d'entrée non déclarée dans la configuration."
    )
    runtime_missing_2d = [
        name for name, available in (("torch", torch_available), ("torchvision", torchvision_available))
        if not available
    ]
    checkpoint_note_2d = (
        "Aucun fichier de poids IRM 2D détecté dans le répertoire de checkpoints."
        if not found2d else
        f"{len(found2d)} fichier(s) de poids détecté(s); ils ne sont pas chargés."
    )
    checkpoint_note_3d = (
        "Aucun fichier de poids IRM 3D détecté dans le répertoire de checkpoints."
        if not found3d else
        f"{len(found3d)} fichier(s) de poids détecté(s); ils ne sont pas chargés."
    )
    reason_2d = (
        f"{checkpoint_note_2d} "
        + ("Runtime incomplet : " + ", ".join(runtime_missing_2d) + " absent(s). " if runtime_missing_2d else "")
        + "Le classifieur exact, la normalisation, la sélection de coupe, l'agrégation des folds "
        "et le mapping complet des classes ne sont pas validés. Aucune inférence n'est exécutée."
    )
    runtime_missing_3d = [
        name for name, available in (("torch", torch_available), ("MONAI", monai_available))
        if not available
    ]
    reason_3d = (
        f"{checkpoint_note_3d} "
        + ("Runtime incomplet : " + ", ".join(runtime_missing_3d) + " absent(s). " if runtime_missing_3d else "")
        + "Le constructeur du classifieur, le prétraitement spatial/intensité, la constitution des canaux "
        "et le mapping des classes ne sont pas validés. Un volume seul ne fournit pas toutes les modalités "
        "déclarées. Aucune inférence n'est exécutée."
    )
    incompatible_runtime = [
        item for item in requirements3d["packages"] if not item["compatible"]
    ]
    if incompatible_runtime:
        reason_3d += " Versions runtime incompatibles avec requirements_irm.txt : " + "; ".join(
            f"{item['package']} {item['actual'] or 'absent'} (attendu {item['expected']})"
            for item in incompatible_runtime
        ) + "."
    if config2d_error:
        reason_2d += " " + config2d_error
    if config3d_error:
        reason_3d += " " + config3d_error
    if requirements3d["error"]:
        reason_3d += " " + requirements3d["error"]
    return {
        "MRI 2D": {
            "checkpoints": [{"name": path.name, "bytes": path.stat().st_size} for path in found2d],
            "checkpoint_count": len(found2d),
            "artifact_inventory": [
                artifact_directory(two_d, "models/checkpoints/irm_2d"),
                artifact_directory(exported_2d, "models/exported/mri_2d"),
            ],
            "architecture": "Les fichiers grade_cnn2d_fold* indiquent un classifieur expérimental, mais son architecture exacte n'est pas définie par le code exécutable du projet. Le UNet2D fourni est un autre modèle, de segmentation à 4 canaux.",
            "known_input": f"{known_2d_size} Canaux, conversion des intensités et choix de coupe non spécifiés.",
            "known_classes": known_grade_mapping,
            "runtime": {"torch": torch_available, "torchvision": torchvision_available},
            "runtime_requirements": requirements2d,
            "inference_available": False,
            "config_error": config2d_error,
            "reason": reason_2d,
        },
        "MRI 3D": {
            "checkpoints": [{"name": path.name, "bytes": path.stat().st_size} for path in found3d],
            "checkpoint_count": len(found3d),
            "artifact_inventory": [
                artifact_directory(three_d, "models/checkpoints/irm_3d"),
                artifact_directory(exported_3d, "models/exported/mri_3d"),
                artifact_directory(
                    exported_irm,
                    "models/exported/irm (artefacts expérimentaux non attribués à une entrée validée)",
                ),
            ],
            "architecture": "Les fichiers idh_cnn_fold* indiquent un classifieur expérimental, mais son architecture exacte n'est pas définie par le code exécutable du projet. Le UNet3D fourni est un autre modèle, de segmentation à 4 canaux.",
            "known_input": f"{known_3d_modalities} {known_3d_size} Aucun contrat complet pour réorienter, rééchantillonner ou normaliser un volume importé.",
            "known_classes": "Le nom des fichiers évoque la cible IDH, mais le mapping de sortie et les classes apprises ne sont pas vérifiés.",
            "runtime": {"torch": torch_available, "monai": monai_available},
            "runtime_requirements": requirements3d,
            "inference_available": False,
            "config_error": config3d_error,
            "reason": reason_3d,
        },
    }
