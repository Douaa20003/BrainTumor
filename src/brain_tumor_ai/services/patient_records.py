"""Patient-scoped MRI upload validation and SQLite persistence."""

from __future__ import annotations

import hashlib
import io
import json
import re
import uuid
import warnings
from datetime import date, datetime
from pathlib import PurePosixPath
from typing import Any

from PIL import Image, UnidentifiedImageError

from . import auth

MAX_MRI_IMAGE_BYTES = 25 * 1024 * 1024
MAX_MRI_IMAGE_PIXELS = 40_000_000
SEX_OPTIONS = ("Female", "Male", "Other", "Prefer not to say")
IMAGE_TYPES = {
    ".png": ("PNG", "image/png"),
    ".jpg": ("JPEG", "image/jpeg"),
    ".jpeg": ("JPEG", "image/jpeg"),
}


class PatientRecordError(ValueError):
    """A patient record or uploaded examination is invalid or unavailable."""


def validate_mri_image(filename: str, data: bytes) -> dict[str, Any]:
    """Validate and fully decode one PNG/JPEG MRI slice without changing its bytes."""
    if not isinstance(filename, str) or not filename.strip():
        raise PatientRecordError("Choose an image file with a valid filename.")
    safe_name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if len(safe_name) > 255 or safe_name in {"", ".", ".."}:
        raise PatientRecordError("The image filename is invalid or too long.")
    suffix = PurePosixPath(safe_name).suffix.casefold()
    expected = IMAGE_TYPES.get(suffix)
    if expected is None:
        raise PatientRecordError("Only PNG, JPG, and JPEG MRI images are supported.")
    if not isinstance(data, bytes) or not data:
        raise PatientRecordError("The selected image is empty or unreadable.")
    if len(data) > MAX_MRI_IMAGE_BYTES:
        raise PatientRecordError("The image exceeds the 25 MiB upload limit.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                width, height = image.size
                if image.format != expected[0]:
                    raise PatientRecordError(
                        "The file extension does not match its image content."
                    )
                if width < 1 or height < 1 or width * height > MAX_MRI_IMAGE_PIXELS:
                    raise PatientRecordError(
                        "The image dimensions are invalid or exceed the 40-megapixel limit."
                    )
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image.load()
    except PatientRecordError:
        raise
    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        EOFError,
        ValueError,
    ) as exc:
        raise PatientRecordError(
            f"The uploaded MRI image is corrupted or unsupported: {exc}"
        ) from exc

    return {
        "file_name": safe_name,
        "mime_type": expected[1],
        "width": int(width),
        "height": int(height),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def _validated_patient_fields(
    patient_id: str,
    first_name: str,
    last_name: str,
    age: int | str,
    sex: str,
    scan_date: date | str,
    clinical_notes: str,
) -> dict[str, Any]:
    normalized_id = patient_id.strip().upper() if isinstance(patient_id, str) else ""
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9._-]{0,63}", normalized_id):
        raise PatientRecordError(
            "Patient ID must be 1-64 letters, digits, dots, underscores, or hyphens."
        )
    first = first_name.strip() if isinstance(first_name, str) else ""
    last = last_name.strip() if isinstance(last_name, str) else ""
    if not first or not last or len(first) > 100 or len(last) > 100:
        raise PatientRecordError(
            "First name and last name are required and must be 100 characters or fewer."
        )
    if any(ord(char) < 32 for char in first + last):
        raise PatientRecordError("Names cannot contain control characters.")
    try:
        parsed_age = int(age)
    except (TypeError, ValueError) as exc:
        raise PatientRecordError("Age must be a whole number from 0 to 120.") from exc
    if isinstance(age, bool) or str(age).strip() not in {
        str(parsed_age),
        f"+{parsed_age}",
    }:
        raise PatientRecordError("Age must be a whole number from 0 to 120.")
    if not 0 <= parsed_age <= 120:
        raise PatientRecordError("Age must be a whole number from 0 to 120.")
    if sex not in SEX_OPTIONS:
        raise PatientRecordError("Select a valid sex value.")
    try:
        if isinstance(scan_date, datetime):
            parsed_date = scan_date.date()
        elif isinstance(scan_date, date):
            parsed_date = scan_date
        elif isinstance(scan_date, str):
            parsed_date = date.fromisoformat(scan_date)
        else:
            raise TypeError("Expected a date or ISO-formatted date string.")
    except (TypeError, ValueError) as exc:
        raise PatientRecordError("Scan date must be a valid date.") from exc
    if parsed_date > date.today():
        raise PatientRecordError("Scan date cannot be in the future.")
    if not isinstance(clinical_notes, str) or len(clinical_notes) > 2000:
        raise PatientRecordError("Clinical notes must be 2,000 characters or fewer.")
    return {
        "patient_id": normalized_id,
        "first_name": first,
        "last_name": last,
        "age": parsed_age,
        "sex": sex,
        "scan_date": parsed_date.isoformat(),
        "clinical_notes": clinical_notes.strip(),
    }


def save_patient_examination(
    owner_email: str,
    *,
    patient_id: str,
    first_name: str,
    last_name: str,
    age: int | str,
    sex: str,
    scan_date: date | str,
    clinical_notes: str,
    file_name: str,
    image_data: bytes,
) -> dict[str, Any]:
    """Upsert an account-scoped patient and append a new, immutable MRI examination."""
    owner = owner_email.strip().lower()
    if not owner:
        raise PatientRecordError(
            "An authenticated account is required to save patient data."
        )
    patient = _validated_patient_fields(
        patient_id, first_name, last_name, age, sex, scan_date, clinical_notes
    )
    image = validate_mri_image(file_name, image_data)
    exam_id = f"EX-{uuid.uuid4().hex.upper()}"

    with auth._conn() as connection:
        account = connection.execute(
            "SELECT 1 FROM users WHERE lower(email)=? AND active=1", (owner,)
        ).fetchone()
        if account is None:
            raise PatientRecordError("The signed-in account is unavailable.")
        connection.execute(
            "INSERT INTO patients(owner_email,patient_id,first_name,last_name,age,sex) "
            "VALUES(?,?,?,?,?,?) ON CONFLICT(owner_email,patient_id) DO UPDATE SET "
            "first_name=excluded.first_name,last_name=excluded.last_name,"
            "age=excluded.age,sex=excluded.sex,updated_at=CURRENT_TIMESTAMP",
            (
                owner,
                patient["patient_id"],
                patient["first_name"],
                patient["last_name"],
                patient["age"],
                patient["sex"],
            ),
        )
        patient_pk = connection.execute(
            "SELECT id FROM patients WHERE owner_email=? AND patient_id=? COLLATE NOCASE",
            (owner, patient["patient_id"]),
        ).fetchone()
        if patient_pk is None:
            raise PatientRecordError("The patient record could not be saved.")
        connection.execute(
            "INSERT INTO examinations("
            "exam_id,patient_pk,owner_email,first_name,last_name,age,sex,scan_date,"
            "clinical_notes,modality,file_name,mime_type,image_width,image_height,"
            "image_sha256,image_data) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                exam_id,
                patient_pk["id"],
                owner,
                patient["first_name"],
                patient["last_name"],
                patient["age"],
                patient["sex"],
                patient["scan_date"],
                patient["clinical_notes"],
                "MRI 2D",
                image["file_name"],
                image["mime_type"],
                image["width"],
                image["height"],
                image["sha256"],
                image_data,
            ),
        )
    return {
        "patient_id": patient["patient_id"],
        "exam_id": exam_id,
        "scan_date": patient["scan_date"],
        "file_name": image["file_name"],
        "mime_type": image["mime_type"],
        "width": image["width"],
        "height": image["height"],
        "sha256": image["sha256"],
    }


def _classification_label(raw_result: str | None) -> str | None:
    try:
        result = json.loads(raw_result) if raw_result else None
    except (json.JSONDecodeError, TypeError):
        return None
    candidates: list[Any] = []
    if isinstance(result, dict):
        candidates.extend(
            result.get(key) for key in ("predicted_class", "class_label", "label")
        )
        predictions = result.get("predictions")
        if isinstance(predictions, list):
            candidates.extend(
                item.get("label") for item in predictions if isinstance(item, dict)
            )
    elif isinstance(result, list):
        candidates.extend(
            item.get("label") for item in result if isinstance(item, dict)
        )
    for label in candidates:
        if isinstance(label, str) and label.strip():
            return label.strip()[:100]
    return None


def list_patients(owner_email: str) -> list[dict[str, Any]]:
    """List only the signed-in account's patients and examination summaries."""
    owner = owner_email.strip().lower()
    with auth._conn() as connection:
        rows = connection.execute(
            "SELECT p.id,p.patient_id,p.first_name,p.last_name,p.age,p.sex,"
            "COUNT(e.exam_id) AS exam_count,MAX(e.scan_date) AS latest_scan_date,"
            "COUNT(DISTINCT e.modality) AS modality_count "
            "FROM patients p LEFT JOIN examinations e "
            "ON e.patient_pk=p.id AND e.owner_email=p.owner_email "
            "WHERE p.owner_email=? GROUP BY p.id "
            "ORDER BY lower(p.last_name),lower(p.first_name),p.patient_id",
            (owner,),
        ).fetchall()
        records = [dict(row) for row in rows]
        for record in records:
            analysis = connection.execute(
                "SELECT a.result_json FROM analyses a JOIN examinations e ON e.exam_id=a.exam_id "
                "WHERE a.user_email=? AND e.patient_pk=? AND lower(a.modality) IN ('mri 2d','irm 2d') "
                "AND lower(a.status) IN ('completed','complete','success') "
                "ORDER BY a.id DESC LIMIT 1",
                (owner, record["id"]),
            ).fetchone()
            record["classification_label"] = (
                _classification_label(analysis["result_json"]) if analysis else None
            )
    return records


def get_patient(owner_email: str, patient_id: str) -> dict[str, Any] | None:
    owner = owner_email.strip().lower()
    normalized_id = patient_id.strip().upper()
    with auth._conn() as connection:
        row = connection.execute(
            "SELECT patient_id,first_name,last_name,age,sex,created_at,updated_at "
            "FROM patients WHERE owner_email=? AND patient_id=? COLLATE NOCASE",
            (owner, normalized_id),
        ).fetchone()
    return dict(row) if row else None


def list_examinations(owner_email: str, patient_id: str) -> list[dict[str, Any]]:
    owner = owner_email.strip().lower()
    normalized_id = patient_id.strip().upper()
    with auth._conn() as connection:
        rows = connection.execute(
            "SELECT e.exam_id,e.first_name,e.last_name,e.age,e.sex,e.scan_date,"
            "e.clinical_notes,e.modality,e.file_name,e.mime_type,e.image_width,"
            "e.image_height,e.image_sha256,e.created_at "
            "FROM examinations e JOIN patients p ON p.id=e.patient_pk "
            "WHERE e.owner_email=? AND p.patient_id=? COLLATE NOCASE "
            "ORDER BY e.scan_date DESC,e.created_at DESC,e.exam_id DESC",
            (owner, normalized_id),
        ).fetchall()
    return [dict(row) for row in rows]


def load_patient_examination(owner_email: str, exam_id: str) -> dict[str, Any]:
    """Load a stored image only when the examination belongs to this account."""
    owner = owner_email.strip().lower()
    with auth._conn() as connection:
        row = connection.execute(
            "SELECT e.*,p.patient_id FROM examinations e "
            "JOIN patients p ON p.id=e.patient_pk AND p.owner_email=e.owner_email "
            "WHERE e.exam_id=? AND e.owner_email=?",
            (exam_id, owner),
        ).fetchone()
    if row is None:
        raise PatientRecordError("Examination not found for this account.")
    return dict(row)
