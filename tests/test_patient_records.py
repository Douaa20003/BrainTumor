"""Patient uploads persist only validated, account-scoped MRI examinations."""

import io
from datetime import date, timedelta

import pytest
from PIL import Image

from brain_tumor_ai.services import auth
from brain_tumor_ai.services.patient_records import (
    PatientRecordError,
    list_examinations,
    list_patients,
    load_patient_examination,
    save_patient_examination,
    validate_mri_image,
)
from brain_tumor_ai.services.store import add_analysis


def _png_bytes(size=(12, 10), image_format="PNG"):
    stream = io.BytesIO()
    Image.new("RGB", size, color=(36, 100, 190)).save(stream, format=image_format)
    return stream.getvalue()


def _add_account(email):
    with auth._conn() as connection:
        connection.execute(
            "INSERT INTO users(email,name,password_hash,salt) VALUES(?,?,?,?)",
            (email, email.split("@", 1)[0], "test-hash", ""),
        )


def _save(owner="alice@example.org", **overrides):
    fields = {
        "patient_id": "patient-001",
        "first_name": "Ada",
        "last_name": "Lovelace",
        "age": 36,
        "sex": "Female",
        "scan_date": date.today(),
        "clinical_notes": "Initial scan",
        "file_name": "scan.png",
        "image_data": _png_bytes(),
    }
    fields.update(overrides)
    return save_patient_examination(owner, **fields)


def test_validates_png_and_jpeg_and_rejects_corrupt_or_mismatched_files():
    png = validate_mri_image("scan.png", _png_bytes())
    jpeg = validate_mri_image("scan.jpeg", _png_bytes(image_format="JPEG"))
    assert (png["mime_type"], png["width"], png["height"]) == ("image/png", 12, 10)
    assert jpeg["mime_type"] == "image/jpeg"
    with pytest.raises(PatientRecordError, match="corrupted"):
        validate_mri_image("broken.png", b"not an image")
    with pytest.raises(PatientRecordError, match="extension"):
        validate_mri_image("scan.jpg", _png_bytes())
    with pytest.raises(PatientRecordError, match="Only PNG"):
        validate_mri_image("scan.tif", _png_bytes())


def test_examination_data_is_persisted_and_account_scoped(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "patients.sqlite")
    auth.init_db()
    _add_account("alice@example.org")
    _add_account("bob@example.org")

    first = _save()
    second = _save(
        first_name="Augusta",
        scan_date=date.today() - timedelta(days=1),
        clinical_notes="Follow-up",
        file_name="follow-up.jpg",
        image_data=_png_bytes(image_format="JPEG"),
    )

    assert first["exam_id"] != second["exam_id"]
    assert len(list_examinations("alice@example.org", "PATIENT-001")) == 2
    patient = list_patients("alice@example.org")[0]
    assert (
        patient["first_name"],
        patient["exam_count"],
        patient["modality_count"],
    ) == (
        "Augusta",
        2,
        1,
    )
    assert list_patients("bob@example.org") == []
    assert list_examinations("bob@example.org", "PATIENT-001") == []
    loaded = load_patient_examination("alice@example.org", first["exam_id"])
    assert loaded["image_data"] == _png_bytes()
    assert loaded["first_name"] == "Ada"
    assert loaded["clinical_notes"] == "Initial scan"
    with pytest.raises(PatientRecordError, match="not found"):
        load_patient_examination("bob@example.org", first["exam_id"])


def test_invalid_patient_fields_do_not_create_records(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "invalid.sqlite")
    auth.init_db()
    _add_account("alice@example.org")
    with pytest.raises(PatientRecordError, match="Age"):
        _save(age="36.5")
    with pytest.raises(PatientRecordError, match="future"):
        _save(scan_date=date.today() + timedelta(days=1))
    with pytest.raises(PatientRecordError, match="Patient ID"):
        _save(patient_id="../private")
    assert list_patients("alice@example.org") == []


def test_patient_card_only_shows_a_completed_mri_classification(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "classification.sqlite")
    auth.init_db()
    _add_account("alice@example.org")
    examination = _save()

    add_analysis(
        "alice@example.org",
        "MRI 2D",
        {"predictions": [{"label": "Glioma"}]},
        exam_id=examination["exam_id"],
        status="completed",
        model_name="validated-checkpoint",
    )
    assert list_patients("alice@example.org")[0]["classification_label"] == "Glioma"

    with auth._conn() as connection:
        connection.execute(
            "UPDATE analyses SET status='failed' WHERE exam_id=?",
            (examination["exam_id"],),
        )
    assert list_patients("alice@example.org")[0]["classification_label"] is None


def test_deleting_account_removes_its_patient_images(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "delete-patient.sqlite")
    auth.init_db()
    _add_account("alice@example.org")
    result = _save()
    auth.delete_user("alice@example.org")
    assert list_patients("alice@example.org") == []
    with pytest.raises(PatientRecordError, match="not found"):
        load_patient_examination("alice@example.org", result["exam_id"])
