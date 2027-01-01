"""Patient-specific classification reports must not invent MRI results."""

import io
from pathlib import Path

from PIL import Image
from streamlit.testing.v1 import AppTest

from brain_tumor_ai.services import auth
from brain_tumor_ai.services.patient_records import list_examinations


def _png_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (12, 10), color=(36, 100, 190)).save(output, format="PNG")
    return output.getvalue()


def test_analyze_upload_routes_to_truthful_patient_report(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "report.sqlite")
    auth.init_db()
    with auth._conn() as connection:
        connection.execute(
            "INSERT INTO users(email,name,password_hash,salt) VALUES(?,?,?,?)",
            ("report@example.org", "Report User", "test-hash", ""),
        )
    token = auth.create_session("report@example.org")
    entrypoint = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(entrypoint, default_timeout=30)
    app.session_state["session_token"] = token
    app.run()
    assert not app.exception

    app.text_input(key="patient_upload_patient_id").set_value("report-patient")
    app.text_input(key="patient_upload_first_name").set_value("Ada")
    app.text_input(key="patient_upload_last_name").set_value("Lovelace")
    app.text_input(key="patient_upload_age").set_value("36")
    app.selectbox(key="patient_upload_sex").select("Female")
    app.file_uploader[0].set_value(("scan.png", _png_bytes(), "image/png"))
    app.run()
    app.button(key="patient_upload_analyze").click().run()

    assert not app.exception, [str(item.value) for item in app.exception]
    assert any("Classification Report" in item.value for item in app.markdown)
    assert any("ANALYSIS INCONCLUSIVE" in item.value for item in app.warning)
    assert any("No model probabilities" in item.value for item in app.info)
    assert len(list_examinations("report@example.org", "REPORT-PATIENT")) == 1
    assert not app.get("vega_lite_chart")


def test_report_route_shows_no_patient_data_for_empty_account(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "empty-report.sqlite")
    auth.init_db()
    with auth._conn() as connection:
        connection.execute(
            "INSERT INTO users(email,name,password_hash,salt) VALUES(?,?,?,?)",
            ("empty-report@example.org", "Empty User", "test-hash", ""),
        )
    token = auth.create_session("empty-report@example.org")
    entrypoint = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    app = AppTest.from_file(entrypoint, default_timeout=30)
    app.session_state["session_token"] = token
    app.session_state["dashboard_page"] = "Classification Report"
    app.run()

    assert not app.exception, [str(item.value) for item in app.exception]
    assert any("No patient examinations" in item.value for item in app.info)
    app.button[0].click().run()
    assert not app.exception, [str(item.value) for item in app.exception]
    assert any("Patient Upload" in item.value for item in app.markdown)
