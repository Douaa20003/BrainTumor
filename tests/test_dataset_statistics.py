import csv

import numpy as np
import pytest
from PIL import Image

from brain_tumor_ai.services.dataset_statistics import collect_dataset_statistics


def _write_tiff(path, size=(12, 10)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color=(30, 60, 90)).save(path, format="TIFF")


def _dataset(stats, dataset_id):
    return next(dataset for dataset in stats["datasets"] if dataset["id"] == dataset_id)


def test_missing_raw_directory_reports_unavailable_not_fake_counts(tmp_path):
    stats = collect_dataset_statistics(tmp_path)

    assert stats["totals"]["datasets_detected"] == 0
    assert stats["totals"]["unique_patients"] is None
    assert stats["totals"]["images_2d"] is None
    assert stats["totals"]["volumes_3d"] is None
    assert stats["totals"]["genomic_files"] is None
    assert all(dataset["status"] == "Non disponible" for dataset in stats["datasets"])
    assert stats["scan_errors"]


def test_lgg_images_masks_and_duplicate_patient_ids_are_counted(tmp_path):
    raw = tmp_path / "data" / "raw"
    lgg = raw / "lgg_mri_segmentation"
    _write_tiff(lgg / "TCGA_CS_4941_19960909_1.tif")
    _write_tiff(lgg / "TCGA_CS_4941_19960909_1_mask.tif")
    _write_tiff(lgg / "TCGA_CS_4941_19960909_2.tif")
    _write_tiff(lgg / "TCGA_CS_4941_19960909_2_mask.tif")

    stats = collect_dataset_statistics(tmp_path)
    dataset = _dataset(stats, "lgg_2d")

    assert dataset["images"] == 2
    assert dataset["masks"] == 2
    assert dataset["paired_images"] == 2
    assert dataset["unpaired_images"] == dataset["unpaired_masks"] == 0
    assert dataset["files"] == 4
    assert dataset["formats"] == {"TIF": 4}
    assert dataset["patients"] == dataset["patients_with_images"] == 1
    assert stats["totals"]["unique_patients"] == 1


def test_nifti_files_are_counted_as_volumes_not_2d_images(tmp_path):
    nib = pytest.importorskip("nibabel")
    raw = tmp_path / "data" / "raw" / "mri_3d"
    raw.mkdir(parents=True)
    volume = nib.Nifti1Image(np.zeros((5, 6, 7), dtype=np.uint8), np.eye(4))
    nib.save(volume, raw / "TCGA-AB-1234_T1.nii")
    nib.save(volume, raw / "TCGA-AB-1234_FLAIR.nii.gz")

    stats = collect_dataset_statistics(tmp_path)
    dataset = _dataset(stats, "mri_3d")

    assert dataset["files"] == dataset["volumes"] == 2
    assert dataset["patients"] == 1
    assert dataset["formats"] == {"NII": 1, "NII.GZ": 1}
    assert dataset["dimensions"] == [{"shape": [5, 6, 7], "count": 2}]
    assert stats["totals"]["images_2d"] is None
    assert stats["totals"]["volumes_3d"] == 2


def test_tcga_raw_table_counts_unique_patients_variables_and_confirmed_labels(tmp_path):
    path = tmp_path / "data" / "raw" / "tcga" / "clinical.csv"
    path.parent.mkdir(parents=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["bcr_patient_barcode", "IDH", "MGMT", "GRADE", "TP53", "EGFR"])
        writer.writerow(["TCGA-AB-1234-01A", "mutated", "methylated", "G3", 1, 0])
        writer.writerow(["TCGA-AB-1234-02A", "mutated", "methylated", "G3", 1, 0])

    stats = collect_dataset_statistics(tmp_path)
    dataset = _dataset(stats, "tcga_genomics")

    assert dataset["files"] == 1
    assert dataset["patients"] == 1
    assert dataset["variables"] == 5
    assert dataset["data_types"] == ["GRADE", "IDH", "MGMT"]
    assert dataset["status"] == "Intégré"
    assert stats["totals"]["unique_patients"] == 1


def test_tcga_patient_ids_are_deduplicated_across_detected_cohorts(tmp_path):
    raw = tmp_path / "data" / "raw"
    lgg = raw / "lgg_mri_segmentation"
    _write_tiff(lgg / "TCGA-AB-1234_slice1.tif")
    _write_tiff(lgg / "TCGA-AB-1234_slice1_mask.tif")
    path = raw / "tcga" / "clinical.csv"
    path.parent.mkdir(parents=True)
    path.write_text(
        "bcr_patient_barcode,IDH\nTCGA-AB-1234-01A,mutated\n",
        encoding="utf-8",
    )

    stats = collect_dataset_statistics(tmp_path)

    assert stats["totals"]["datasets_detected"] == 2
    assert stats["totals"]["unique_patients"] == 1


def test_incompatible_cohort_identifiers_are_not_summed(tmp_path):
    raw = tmp_path / "data" / "raw"
    lgg = raw / "lgg_mri_segmentation"
    _write_tiff(lgg / "TCGA-AB-1234_slice1.tif")
    _write_tiff(lgg / "TCGA-AB-1234_slice1_mask.tif")
    path = raw / "tcga" / "clinical.csv"
    path.parent.mkdir(parents=True)
    path.write_text("patient_id,IDH\ncohort_patient_1,mutated\n", encoding="utf-8")

    stats = collect_dataset_statistics(tmp_path)

    assert stats["totals"]["unique_patients"] is None
    assert "Cohortes non additionnées" in stats["totals"]["unique_patients_note"]


def test_model_exports_and_prediction_files_are_not_raw_genomic_datasets(tmp_path):
    raw_tcga = tmp_path / "data" / "raw" / "tcga"
    raw_tcga.mkdir(parents=True)
    for name in ("predictions.csv", "patients_oof.csv", "features_irm.csv"):
        (raw_tcga / name).write_text("patient_id,IDH\nP1,mutated\n", encoding="utf-8")
    exports = tmp_path / "models" / "exported" / "tcga"
    exports.mkdir(parents=True)
    (exports / "results.csv").write_text("patient_id,IDH\nP1,mutated\n", encoding="utf-8")

    stats = collect_dataset_statistics(tmp_path)

    assert stats["totals"]["datasets_detected"] == 0
    assert stats["totals"]["genomic_files"] is None
    assert _dataset(stats, "tcga_genomics")["files"] == 0
    assert stats["unclassified_files"] == 3


def test_external_lgg_source_and_derived_exports_are_reported_separately(
    tmp_path, monkeypatch
):
    external_lgg = tmp_path / "outside" / "kaggle_3m"
    patient_dir = external_lgg / "TCGA_CS_4941"
    _write_tiff(patient_dir / "TCGA_CS_4941_19960909_1.tif")
    _write_tiff(patient_dir / "TCGA_CS_4941_19960909_1_mask.tif")
    (external_lgg / "data.csv").write_text(
        "Patient,Grade\nTCGA_CS_4941,1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("BRAIN_COUNCIL_LGG_DATASET_PATH", str(external_lgg))

    mri_exports = tmp_path / "models" / "exported" / "irm"
    mri_exports.mkdir(parents=True)
    (mri_exports / "labels_clean.csv").write_text(
        "ID,label\npatient-a,0\npatient-a,1\npatient-b,0\n",
        encoding="utf-8",
    )
    source_checkpoints = tmp_path / "models" / "checkpoints" / "irm_3d"
    source_checkpoints.mkdir(parents=True)
    (source_checkpoints / "fold_0.pt").write_bytes(b"checkpoint-not-loaded")

    stats = collect_dataset_statistics(tmp_path)
    lgg = _dataset(stats, "lgg_2d")
    mri_3d = _dataset(stats, "mri_3d")

    assert lgg["raw_path"] == str(external_lgg)
    assert lgg["raw_scope"] == "externe"
    assert lgg["status"] == "Disponible (externe)"
    assert lgg["images"] == lgg["masks"] == lgg["paired_images"] == 1
    assert lgg["metadata"]["rows"] == 1
    assert stats["raw_root_exists"] is False
    assert stats["totals"]["datasets_detected"] == 1
    assert mri_3d["detected"] is False
    assert mri_3d["exports"]["patient_records"]["rows"] == 3
    assert mri_3d["exports"]["patient_records"]["unique_identifiers"] == 2
    assert mri_3d["exports"]["source_checkpoints"] == ["fold_0.pt"]

