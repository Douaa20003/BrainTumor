"""MRI upload/viewer tests use tiny in-memory fixtures, never patient data."""

import gzip
import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from brain_tumor_ai.data.mri_dataset_testing import (
    MRIFileError,
    collect_2d_uploads,
    collect_3d_uploads,
    inspect_2d_images,
    inspect_3d_volumes,
    inspect_zip,
    model_compatibility,
    slice_count,
    slice_to_uint8,
    volume_slice,
)


def _image_bytes(image_format: str, size: tuple[int, int] = (10, 8)) -> bytes:
    output = io.BytesIO()
    Image.new("RGB", size, color=(24, 64, 128)).save(output, format=image_format)
    return output.getvalue()


@pytest.mark.parametrize("image_format,suffix", [("PNG", ".png"), ("TIFF", ".tif")])
def test_imports_png_and_tiff(image_format, suffix):
    result = inspect_2d_images([(f"fixture{suffix}", _image_bytes(image_format))])
    assert result["stats"]["images"] == 1
    assert result["images"][0]["width"] == 10
    assert result["images"][0]["height"] == 8
    assert result["images"][0]["channels"] == 3


def test_mask_is_associated_by_exact_relative_basename():
    result = inspect_2d_images([
        ("case/image.tif", _image_bytes("TIFF")),
        ("case/image_mask.tif", _image_bytes("TIFF", (10, 8))),
    ])
    assert result["stats"]["paired"] == 1
    assert result["pairs"][0]["image"]["name"] == "case/image.tif"
    assert result["pairs"][0]["mask"]["name"] == "case/image_mask.tif"


def test_mask_pair_with_different_dimensions_is_flagged():
    result = inspect_2d_images([
        ("case/image.png", _image_bytes("PNG", (10, 8))),
        ("case/image_mask.png", _image_bytes("PNG", (9, 8))),
    ])
    assert result["stats"]["paired"] == 1
    assert result["stats"]["dimension_mismatch"] == 1
    assert result["pairs"][0]["dimensions_match"] is False


def test_multiple_2d_images_are_inspected_together():
    result = inspect_2d_images([
        ("first.png", _image_bytes("PNG")),
        ("second.png", _image_bytes("PNG", (12, 9))),
    ])
    assert result["stats"]["images"] == 2
    assert {item["width"] for item in result["images"]} == {10, 12}


def test_zip_upload_is_inspected_without_extraction():
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("dataset/image.png", _image_bytes("PNG"))
    members = inspect_zip(output.getvalue(), "dataset.zip")
    assert members[0][0] == "dataset/image.png"
    result = inspect_2d_images([("dataset.zip", output.getvalue())])
    assert result["stats"]["images"] == 1


def test_zip_path_traversal_and_invalid_images_are_rejected():
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr("../outside.png", _image_bytes("PNG"))
    with pytest.raises(MRIFileError, match="Chemin dangereux"):
        inspect_zip(output.getvalue(), "unsafe.zip")
    with pytest.raises(MRIFileError, match="Image illisible"):
        inspect_2d_images([("bad.png", b"not an image")])


def test_cumulative_uncompressed_2d_zip_content_is_limited(monkeypatch):
    import brain_tumor_ai.data.mri_dataset_testing as mri_testing

    image = _image_bytes("TIFF", (24, 24))
    archives = []
    for index in range(2):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"dataset_{index}.tif", image)
        archives.append((f"dataset_{index}.zip", output.getvalue()))
    monkeypatch.setattr(mri_testing, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", len(image) + 1)
    with pytest.raises(MRIFileError, match="cumulée"):
        collect_2d_uploads(archives)


def test_nifti_metadata_and_three_plane_viewer():
    nib = pytest.importorskip("nibabel")
    data = np.arange(5 * 6 * 7, dtype=np.int16).reshape((5, 6, 7))
    image = nib.Nifti1Image(data, np.diag([1.2, 1.5, 2.0, 1.0]))
    raw = gzip.compress(image.to_bytes())
    result = inspect_3d_volumes([("fixture.nii.gz", raw)])
    volume = result["volumes"][0]
    assert volume["shape"] == (5, 6, 7)
    assert volume["spacing"] == pytest.approx((1.2, 1.5, 2.0))
    assert volume["spacing_unit"] == "unknown"
    assert volume["orientation"] == ("R", "A", "S")
    assert volume["minimum"] == 0
    assert volume["maximum"] == 209
    assert slice_count(volume["data"], "Axial") == 7
    assert slice_count(volume["data"], "Coronal") == 6
    assert slice_count(volume["data"], "Sagittal") == 5
    for plane in ("Axial", "Coronal", "Sagittal"):
        assert volume_slice(volume["data"], plane, 0).ndim == 2
        assert slice_to_uint8(volume_slice(volume["data"], plane, 0)).dtype == np.uint8


def test_nifti_volumes_in_zip_are_inspected_without_extraction():
    nib = pytest.importorskip("nibabel")
    image = nib.Nifti1Image(np.ones((5, 6, 7), dtype=np.uint8), np.eye(4))
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("volumes/fixture.nii.gz", gzip.compress(image.to_bytes()))
    result = inspect_3d_volumes([("volumes.zip", output.getvalue())])
    assert len(result["volumes"]) == 1
    assert result["volumes"][0]["name"] == "volumes/fixture.nii.gz"
    assert result["volumes"][0]["minimum"] == 1


def test_nifti_orientation_and_spacing_match_canonical_volume():
    nib = pytest.importorskip("nibabel")
    data = np.zeros((5, 6, 7), dtype=np.uint8)
    affine = np.array([
        [0.0, -2.0, 0.0, 0.0],
        [1.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 3.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])
    image = nib.Nifti1Image(data, affine)
    result = inspect_3d_volumes([("rotated.nii", image.to_bytes())])
    volume = result["volumes"][0]
    assert volume["orientation"] == ("A", "L", "S")
    assert volume["spacing"] == pytest.approx((1.5, 2.0, 3.0))
    assert volume["canonical_shape"] == (6, 5, 7)
    assert volume["canonical_spacing"] == pytest.approx((2.0, 1.5, 3.0))


def test_cumulative_uncompressed_3d_zip_content_is_limited(monkeypatch):
    import brain_tumor_ai.data.mri_dataset_testing as mri_testing

    nib = pytest.importorskip("nibabel")
    volume = nib.Nifti1Image(np.zeros((5, 6, 7), dtype=np.uint8), np.eye(4)).to_bytes()
    archives = []
    for index in range(2):
        output = io.BytesIO()
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(f"volume_{index}.nii", volume)
        archives.append((f"volumes_{index}.zip", output.getvalue()))
    monkeypatch.setattr(mri_testing, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", len(volume) + 1)
    with pytest.raises(MRIFileError, match="cumulée"):
        collect_3d_uploads(archives)


def test_gzipped_nifti_is_limited_after_decompression(monkeypatch):
    import brain_tumor_ai.data.mri_dataset_testing as mri_testing

    nib = pytest.importorskip("nibabel")
    nifti = nib.Nifti1Image(np.zeros((5, 6, 7), dtype=np.uint8), np.eye(4)).to_bytes()
    compressed = gzip.compress(nifti)
    monkeypatch.setattr(mri_testing, "MAX_ARCHIVE_UNCOMPRESSED_BYTES", len(compressed) + 1)
    with pytest.raises(MRIFileError, match="décompressé"):
        inspect_3d_volumes([("volume.nii.gz", compressed)])


def test_invalid_nifti_and_slice_index_are_reported():
    with pytest.raises(MRIFileError, match="En-tête NIfTI illisible"):
        inspect_3d_volumes([("broken.nii", b"not nifti")])
    with pytest.raises(MRIFileError, match="Archive gzip NIfTI invalide"):
        inspect_3d_volumes([("broken.nii.gz", b"not gzip")])
    with pytest.raises(MRIFileError, match="hors limites"):
        volume_slice(np.zeros((3, 4, 5)), "Axial", 5)


def test_model_testing_remains_disabled_without_validated_inference_contract(tmp_path):
    status = model_compatibility(str(tmp_path))
    assert status["MRI 2D"]["checkpoint_count"] == 0
    assert status["MRI 3D"]["checkpoint_count"] == 0
    assert status["MRI 2D"]["inference_available"] is False
    assert status["MRI 3D"]["inference_available"] is False
    assert "Aucun fichier de poids" in status["MRI 2D"]["reason"]
    assert "tcga" not in repr(status).casefold()


def test_model_audit_reports_partial_configs_without_enabling_inference(tmp_path):
    two_d = tmp_path / "models" / "checkpoints" / "irm_2d"
    three_d = tmp_path / "models" / "checkpoints" / "irm_3d"
    two_d.mkdir(parents=True)
    three_d.mkdir(parents=True)
    (two_d / "grade_cnn2d_fold0.pt").write_bytes(b"not loaded")
    (two_d / "fusion2d_config.json").write_text(
        '{"img_size": 224, "grade_1_is": "G3"}', encoding="utf-8"
    )
    exported_2d = tmp_path / "models" / "exported" / "mri_2d"
    exported_2d.mkdir(parents=True)
    (exported_2d / "grade_cnn2d_fold1.pt").write_bytes(b"not loaded")
    (three_d / "idh_cnn_fold0.pt").write_bytes(b"not loaded")
    (three_d / "config_irm.json").write_text(
        '{"mods": ["T1c", "FLAIR"], "size": 96}', encoding="utf-8"
    )
    (three_d / "requirements_irm.txt").write_text(
        "torch==99.0.0\n", encoding="utf-8"
    )

    status = model_compatibility(str(tmp_path))

    assert status["MRI 2D"]["checkpoint_count"] == 1
    assert "224 × 224" in status["MRI 2D"]["known_input"]
    assert "indice 1 → G3" in status["MRI 2D"]["known_classes"]
    assert status["MRI 2D"]["artifact_inventory"][1]["files"] == [
        "grade_cnn2d_fold1.pt"
    ]
    assert status["MRI 3D"]["checkpoint_count"] == 1
    assert status["MRI 3D"]["artifact_inventory"][1]["present"] is False
    assert "T1c, FLAIR" in status["MRI 3D"]["known_input"]
    assert "96" in status["MRI 3D"]["known_input"]
    assert status["MRI 3D"]["runtime_requirements"]["packages"][0] == {
        "package": "torch",
        "expected": "99.0.0",
        "actual": None,
        "compatible": False,
    }
    assert status["MRI 2D"]["inference_available"] is False
    assert status["MRI 3D"]["inference_available"] is False
