"""Canonical local paths for the research dataset modalities and model exports."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

LGG_DATASET_ENV = "BRAIN_COUNCIL_LGG_DATASET_PATH"
PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class DatasetRegistration:
    dataset_id: str
    name: str
    modality: str
    raw_root: Path
    external_raw_path: Path | None
    exported_path: Path
    checkpoint_path: Path
    inference_status: str


def build_dataset_registry(project_root: str | Path) -> dict[str, DatasetRegistration]:
    """Resolve source and artifact locations without moving or loading model data."""
    root = Path(project_root).expanduser().resolve()
    raw_root = root / "data" / "raw"
    configured_lgg = os.environ.get(LGG_DATASET_ENV, "").strip()
    if configured_lgg:
        lgg_path = Path(configured_lgg).expanduser().resolve()
    elif root == PROJECT_ROOT:
        lgg_path = (
            Path.home()
            / "Downloads"
            / "archive (1)"
            / "lgg-mri-segmentation"
            / "kaggle_3m"
        )
    else:
        lgg_path = None

    return {
        "lgg_2d": DatasetRegistration(
            dataset_id="lgg_2d",
            name="LGG MRI Segmentation",
            modality="IRM 2D",
            raw_root=raw_root,
            external_raw_path=lgg_path,
            exported_path=root / "models" / "exported" / "mri_2d",
            checkpoint_path=root / "models" / "checkpoints" / "irm_2d",
            inference_status="Désactivée : le classifieur de grade n'est pas un segmentateur.",
        ),
        "mri_3d": DatasetRegistration(
            dataset_id="mri_3d",
            name="Dataset IRM 3D",
            modality="IRM 3D",
            raw_root=raw_root,
            external_raw_path=None,
            exported_path=root / "models" / "exported" / "irm",
            checkpoint_path=root / "models" / "checkpoints" / "irm_3d",
            inference_status="Désactivée : contrat d'inférence 3D non validé.",
        ),
        "tcga_genomics": DatasetRegistration(
            dataset_id="tcga_genomics",
            name="Dataset génomique TCGA",
            modality="Génomique",
            raw_root=raw_root,
            external_raw_path=None,
            exported_path=root / "models" / "exported" / "tcga",
            checkpoint_path=root / "models" / "checkpoints" / "tcga",
            inference_status="À valider : le contrat des colonnes brutes doit être rétabli.",
        ),
    }


def get_dataset_registration(
    project_root: str | Path,
    dataset_id: str,
) -> DatasetRegistration:
    """Return one registered modality for reusable analysis-page loaders."""
    try:
        return build_dataset_registry(project_root)[dataset_id]
    except KeyError as error:
        raise ValueError(f"Modalité de dataset inconnue : {dataset_id}") from error
