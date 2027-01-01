"""Patient Upload page for authenticated, patient-scoped MRI examinations."""

from __future__ import annotations

import html
from datetime import date

import streamlit as st

from .patient_records import (
    SEX_OPTIONS,
    PatientRecordError,
    get_patient,
    list_examinations,
    list_patients,
    save_patient_examination,
    validate_mri_image,
)

FORM_KEYS = {
    "patient_id": "patient_upload_patient_id",
    "first_name": "patient_upload_first_name",
    "last_name": "patient_upload_last_name",
    "age": "patient_upload_age",
    "sex": "patient_upload_sex",
    "scan_date": "patient_upload_scan_date",
    "clinical_notes": "patient_upload_clinical_notes",
}


def _sync_patient_form(owner_email: str) -> None:
    selected_id = st.session_state.get("patient_upload_selected_patient")
    loaded_id = st.session_state.get("patient_upload_loaded_patient", object())
    if selected_id == loaded_id:
        return
    patient = get_patient(owner_email, selected_id) if selected_id else None
    values = {
        "patient_id": patient["patient_id"] if patient else "",
        "first_name": patient["first_name"] if patient else "",
        "last_name": patient["last_name"] if patient else "",
        "age": str(patient["age"]) if patient else "",
        "sex": patient["sex"] if patient else "",
        "scan_date": date.today(),
        "clinical_notes": "",
    }
    for field, value in values.items():
        st.session_state[FORM_KEYS[field]] = value
    st.session_state["patient_upload_loaded_patient"] = selected_id


def _render_patient_cards(owner_email: str, records: list[dict]) -> None:
    st.markdown("#### PATIENT RECORDS")
    st.caption("Select a patient from the institutional database to begin analysis.")
    if not records:
        st.info("No patient records are available for this account yet.")
        return
    for start in range(0, len(records), 3):
        columns = st.columns(3, gap="medium")
        for column, patient in zip(columns, records[start : start + 3]):
            with column, st.container(border=True):
                patient_id = html.escape(str(patient["patient_id"]))
                full_name = html.escape(
                    f"{patient['first_name']} {patient['last_name']}"
                )
                st.markdown(f"**👤 {patient_id}**")
                st.write(full_name)
                st.caption(
                    f"{patient['age']} years · {patient['sex']} · "
                    f"{patient['latest_scan_date'] or 'No examination yet'}"
                )
                st.caption(
                    f"{patient['exam_count']} examination(s) · "
                    f"{patient['modality_count']} modality type(s)"
                )
                if patient["classification_label"]:
                    st.markdown(
                        f"Classification: **{html.escape(patient['classification_label'])}**"
                    )
                if st.button(
                    "Load patient",
                    key=f"patient_upload_select_{patient['id']}",
                    width="stretch",
                    type=(
                        "primary"
                        if st.session_state.get("patient_upload_selected_patient")
                        == patient["patient_id"]
                        else "secondary"
                    ),
                ):
                    st.session_state["patient_upload_selected_patient"] = patient[
                        "patient_id"
                    ]
                    st.rerun()
    selected_id = st.session_state.get("patient_upload_selected_patient")
    if selected_id:
        examinations = list_examinations(owner_email, selected_id)
        st.markdown(f"**Examination history · {html.escape(selected_id)}**")
        if not examinations:
            st.caption("No previous examinations are stored for this patient.")
        for examination in examinations:
            st.caption(
                f"{examination['scan_date']} · {examination['modality']} · "
                f"{examination['file_name']} · {examination['image_width']}×"
                f"{examination['image_height']} · {examination['exam_id']}"
            )
            if st.button(
                "Open classification report",
                key=f"patient_upload_report_{examination['exam_id']}",
            ):
                st.session_state["classification_report_patient_id"] = selected_id
                st.session_state["classification_report_exam_id"] = examination[
                    "exam_id"
                ]
                st.session_state["pending_dashboard_page"] = "Classification Report"
                st.rerun()


def render_patient_upload(owner_email: str) -> None:
    st.markdown(
        """
        <style>
        .patient-upload-header h1 {
            color:#202B40!important; font-size:2rem!important; margin-bottom:.2rem;
        }
        .patient-upload-header p { color:#718096!important; font-size:.95rem; margin-top:0; }
        .patient-upload-section { color:#202B40; letter-spacing:.09em; font-size:.78rem; font-weight:700; }
        .st-key-patient_upload_action button {
            min-height:46px; font-weight:700; letter-spacing:.035em;
            background:#2864E8!important; color:#FFFFFF!important;
        }
        .st-key-patient_upload_action button:hover { background:#1F55CF!important; }
        body .stApp,body [data-testid="stAppViewContainer"],body section[data-testid="stMain"] {
            background:#FFFFFF!important;
        }
        body .stApp [data-testid="stVerticalBlockBorderWrapper"] {
            background:#FFFFFF!important; border:1px solid #DCE6F3!important;
            border-radius:12px!important; box-shadow:0 2px 8px #202B400A!important;
        }
        body .stApp input:not([type="checkbox"]),body .stApp textarea,
        body .stApp [data-baseweb="select"] > div {
            background:#FFFFFF!important; border-color:#DCE6F3!important; border-radius:8px!important;
        }
        body .stApp input:not([type="checkbox"]):focus,body .stApp textarea:focus {
            border-color:#2864E8!important; box-shadow:0 0 0 2px #2864E820!important;
        }
        [data-testid="stFileUploaderDropzone"] {
            min-height:184px!important; box-sizing:border-box; padding:18px!important;
            display:flex!important; flex-direction:column!important;
            align-items:center!important; justify-content:center!important; gap:8px!important;
            border:1.5px dashed #9BB9DC!important; border-radius:12px!important;
            background:#F8FBFF!important;
        }
        [data-testid="stFileUploaderDropzone"]::before {
            content:"cloud_upload"; order:1; color:#2864E8; font-size:38px; line-height:1;
            font-family:"Material Symbols Rounded";
        }
        [data-testid="stFileUploaderDropzone"]::after {
            content:attr(aria-label); order:2; color:#202B40; font-size:.98rem; font-weight:650;
        }
        [data-testid="stFileUploaderDropzone"] > span { order:3; }
        [data-testid="stFileUploaderDropzoneInstructions"] {
            order:4; margin:0!important; color:#718096!important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] span { display:none!important; }
        [data-testid="stFileUploaderDropzoneInstructions"]::after {
            content:"MRI image (PNG/JPG/JPEG) · NIfTI and ZIP unavailable";
            color:#718096; font-size:.82rem;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background:#2864E8!important; color:#FFFFFF!important;
            border-radius:8px!important;
        }
        [data-testid="stFileUploaderDropzone"] button [data-testid="stIconMaterial"] {
            display:none!important;
        }
        [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {
            font-size:0!important; color:#FFFFFF!important; margin:0!important;
        }
        [data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after {
            content:"Browse Files"; font-size:.85rem; font-weight:600;
        }
        @media(max-width:760px) {
            [data-testid="stHorizontalBlock"] { flex-wrap:wrap; }
        }
        </style>
        <div class="patient-upload-header">
          <h1>Patient Upload</h1>
          <p>Upload MRI data for AI-powered analysis.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _sync_patient_form(owner_email)
    flash = st.session_state.pop("patient_upload_notice", None)
    if flash:
        st.warning(flash)

    with st.container(border=True):
        st.markdown(
            '<div class="patient-upload-section">PATIENT INFORMATION</div>',
            unsafe_allow_html=True,
        )
        selected_id = st.session_state.get("patient_upload_selected_patient")
        if selected_id and st.button(
            "Start a new patient record", key="patient_upload_new_patient"
        ):
            st.session_state["patient_upload_selected_patient"] = None
            st.rerun()
        fields = st.columns([1.15, 1, 1, 0.68, 1, 1.15], gap="small")
        fields[0].text_input(
            "Patient ID",
            key=FORM_KEYS["patient_id"],
            max_chars=64,
            disabled=bool(selected_id),
        )
        fields[1].text_input("First Name", key=FORM_KEYS["first_name"], max_chars=100)
        fields[2].text_input("Last Name", key=FORM_KEYS["last_name"], max_chars=100)
        fields[3].text_input(
            "Age",
            key=FORM_KEYS["age"],
            max_chars=3,
            help="Whole years, from 0 to 120.",
        )
        fields[4].selectbox(
            "Sex",
            options=["", *SEX_OPTIONS],
            format_func=lambda value: "Select..." if value == "" else value,
            key=FORM_KEYS["sex"],
        )
        fields[5].date_input(
            "Scan Date",
            min_value=date(1900, 1, 1),
            max_value=date.today(),
            key=FORM_KEYS["scan_date"],
        )
        st.text_area(
            "Clinical Notes (optional)",
            key=FORM_KEYS["clinical_notes"],
            max_chars=2000,
            height=76,
        )

    st.markdown("#### MRI IMAGE")
    st.caption("PNG, JPG, or JPEG · one 2D image per examination · maximum 25 MiB.")
    upload = st.file_uploader(
        "Drag & drop your files here.",
        type=["png", "jpg", "jpeg"],
        max_upload_size=25,
        key="patient_upload_image",
        label_visibility="collapsed",
        help="NIfTI and ZIP are disabled until a validated processing pipeline is available.",
    )
    image_data = upload.getvalue() if upload is not None else None
    image_info = None
    if upload is not None:
        try:
            image_info = validate_mri_image(upload.name, image_data)
            st.image(
                image_data,
                caption=f"{image_info['file_name']} · {image_info['width']}×{image_info['height']}",
                width="stretch",
            )
        except PatientRecordError as error:
            st.error(str(error))

    with st.container(key="patient_upload_action"):
        analyze = st.button(
            "ANALYZE MRI",
            type="primary",
            width="stretch",
            disabled=upload is None or image_info is None,
            key="patient_upload_analyze",
        )
    if analyze and upload is not None:
        age_value = st.session_state[FORM_KEYS["age"]]
        try:
            result = save_patient_examination(
                owner_email,
                patient_id=st.session_state[FORM_KEYS["patient_id"]],
                first_name=st.session_state[FORM_KEYS["first_name"]],
                last_name=st.session_state[FORM_KEYS["last_name"]],
                age=age_value,
                sex=st.session_state[FORM_KEYS["sex"]],
                scan_date=st.session_state[FORM_KEYS["scan_date"]],
                clinical_notes=st.session_state[FORM_KEYS["clinical_notes"]],
                file_name=upload.name,
                image_data=image_data,
            )
        except PatientRecordError as error:
            st.error(str(error))
        else:
            st.session_state["patient_upload_selected_patient"] = result["patient_id"]
            st.session_state["classification_report_patient_id"] = result["patient_id"]
            st.session_state["classification_report_exam_id"] = result["exam_id"]
            st.session_state["pending_dashboard_page"] = "Classification Report"
            st.rerun()

    st.divider()
    st.markdown(
        '<div class="patient-upload-section" style="text-align:center">'
        "OR LOAD FROM CLINICAL DATABASE</div>",
        unsafe_allow_html=True,
    )
    records = list_patients(owner_email)
    _render_patient_cards(owner_email, records)
