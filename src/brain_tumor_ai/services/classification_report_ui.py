"""Patient-specific MRI report UI with explicit unavailable-inference status."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from brain_tumor_ai.data.mri_dataset_testing import model_compatibility

from .patient_records import (
    PatientRecordError,
    list_examinations,
    list_patients,
    load_patient_examination,
)

ROOT = Path(__file__).resolve().parents[3]


def _patient_label(patient: dict) -> str:
    return f"{patient['patient_id']} · {patient['first_name']} {patient['last_name']}"


def render_classification_report(owner_email: str) -> None:
    st.markdown(
        """
        <style>
        body .stApp,body [data-testid="stAppViewContainer"],
        body section[data-testid="stMain"] {
            background:#FFFFFF!important;
        }
        body .stApp [data-testid="stVerticalBlockBorderWrapper"] {
            background:#FFFFFF!important; border:1px solid #DCE6F3!important;
            border-radius:12px!important; box-shadow:0 2px 8px #202B400A!important;
        }
        body .stApp input:not([type="checkbox"]),
        body .stApp [data-baseweb="select"] > div {
            background:#FFFFFF!important; border-color:#DCE6F3!important;
            border-radius:8px!important;
        }
        body .stApp [data-testid="stAlertContainer"] {
            background:#EEF5FF!important; border:1px solid #DCE6F3!important;
            border-left:4px solid #2864E8!important; border-radius:8px!important;
            color:#202B40!important;
        }
        body .stApp [data-testid="stAlert"] p {
            color:#202B40!important;
        }
        .classification-report-header h1 {
            color:#202B40!important; font-size:2rem!important; margin-bottom:.2rem;
        }
        .classification-report-header p {
            color:#718096!important; font-size:.95rem; margin-top:0;
        }
        .classification-result {
            background:#EEF5FF; border:1px solid #DCE6F3;
            border-radius:12px; padding:1.25rem;
        }
        .classification-result h2 {
            color:#202B40!important; text-align:center; font-size:1.55rem;
        }
        </style>
        <div class="classification-report-header">
          <h1>Classification Report</h1>
          <p>AI-powered brain tumor classification results.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    patients = list_patients(owner_email)
    if not patients:
        st.info("No patient examinations are available for this account.")
        if st.button("Go to Patient Upload", type="primary"):
            st.session_state["pending_dashboard_page"] = "Patient Upload"
            st.rerun()
        return

    patient_by_id = {patient["patient_id"]: patient for patient in patients}
    patient_ids = list(patient_by_id)
    preferred_patient = st.session_state.get("classification_report_patient_id")
    patient_index = (
        patient_ids.index(preferred_patient) if preferred_patient in patient_ids else 0
    )
    selected_patient_id = st.selectbox(
        "Patient",
        patient_ids,
        index=patient_index,
        format_func=lambda patient_id: _patient_label(patient_by_id[patient_id]),
        key="classification_report_patient_select",
    )
    examinations = list_examinations(owner_email, selected_patient_id)
    if not examinations:
        st.info("This patient has no saved MRI examinations.")
        return

    exam_ids = [examination["exam_id"] for examination in examinations]
    preferred_exam = st.session_state.get("classification_report_exam_id")
    if (
        st.session_state.get("classification_report_loaded_patient")
        != selected_patient_id
    ):
        st.session_state["classification_report_exam_select"] = (
            preferred_exam if preferred_exam in exam_ids else exam_ids[0]
        )
        st.session_state["classification_report_loaded_patient"] = selected_patient_id
    selected_exam_id = st.selectbox(
        "Examination",
        exam_ids,
        format_func=lambda exam_id: next(
            f"{item['scan_date']} · {item['file_name']} · {exam_id}"
            for item in examinations
            if item["exam_id"] == exam_id
        ),
        key="classification_report_exam_select",
    )
    st.session_state["classification_report_patient_id"] = selected_patient_id
    st.session_state["classification_report_exam_id"] = selected_exam_id

    try:
        examination = load_patient_examination(owner_email, selected_exam_id)
    except PatientRecordError as error:
        st.error(str(error))
        return

    model = model_compatibility(str(ROOT))["MRI 2D"]
    st.warning(
        "ANALYSIS INCONCLUSIVE — no classification was run for this examination. "
        "The MRI classifier contract is not validated."
    )

    details = st.columns(4)
    details[0].metric("Patient ID", examination["patient_id"])
    details[1].metric("Examination ID", examination["exam_id"])
    details[2].metric("MRI scan date", examination["scan_date"])
    details[3].metric(
        "Image dimensions",
        f"{examination['image_width']} × {examination['image_height']}",
    )

    input_column, result_column = st.columns([1, 2], gap="large")
    with input_column, st.container(border=True):
        st.caption("INPUT SLICE")
        st.image(
            examination["image_data"],
            caption=examination["file_name"],
            width="stretch",
        )
    with result_column:
        st.markdown(
            '<div class="classification-result"><h2>ANALYSIS INCONCLUSIVE</h2></div>',
            unsafe_allow_html=True,
        )
        st.write(
            "Predicted class: **not available** · Confidence: **not computed** · "
            "Model used: **none**"
        )
        st.caption(model["reason"])

    st.subheader("PRE-CLASS PROBABILITY DISTRIBUTION")
    st.info(
        "No model probabilities are available. A probability chart is omitted because "
        "no classification was executed."
    )

    with st.expander("Clinical Context"):
        st.markdown(
            f"""
            - **Patient:** {examination["first_name"]} {examination["last_name"]}
            - **Age:** {examination["age"]}
            - **Sex:** {examination["sex"]}
            - **Clinical notes:** {examination["clinical_notes"] or "None supplied"}

            This page contains no AI classification or diagnosis. The uploaded image
            format does not by itself establish that the image is an MRI. Any clinical
            interpretation requires review by a qualified professional.
            """
        )

    with st.expander("Explainability (Grad-CAM)"):
        st.info(
            "Grad-CAM is unavailable because no compatible classification model was "
            "executed. No heatmap or blended visualization has been generated."
        )

    with st.container(border=True):
        st.subheader("Risk & Quality Signals")
        st.markdown(
            f"""
            - Classification uncertainty: no prediction was produced.
            - Image file: {examination["mime_type"]}, {examination["image_width"]} × {examination["image_height"]}.
            - MRI 2D checkpoints detected: {model["checkpoint_count"]}; none was used.
            - Model input, preprocessing, and complete class mapping are not validated.
            - Segmentation and tumor measurements are unavailable; no mask was generated.
            """
        )
