"""Streamlit UI for MRI file inspection and 2D/3D visualization."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from brain_tumor_ai.data.mri_dataset_testing import (
    MRIFileError,
    inspect_2d_images,
    inspect_3d_volumes,
    model_compatibility,
    slice_count,
    slice_to_uint8,
    volume_slice,
)

ROOT = Path(__file__).resolve().parents[3]


def _uploaded_bytes(files) -> list[tuple[str, bytes]]:
    return [(item.name, item.getvalue()) for item in files]


def _upload_signature(files) -> tuple[tuple, ...]:
    return tuple(
        (
            item.name,
            item.size,
            getattr(item, "file_id", None),
            getattr(item, "last_modified", None),
        )
        for item in (files or [])
    )


def _history_entry(kind: str, filenames: list[str], count: int, total_bytes: int) -> dict:
    return {
        "time": datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "type": kind,
        "files": filenames,
        "items": count,
        "bytes": total_bytes,
    }


def _model_status(name: str, details: dict) -> None:
    st.subheader(name)
    st.write(f"Fichiers de poids détectés: {details['checkpoint_count']}")
    if details["checkpoints"]:
        st.dataframe(pd.DataFrame(details["checkpoints"]), hide_index=True, width="stretch")
    st.write(f"Architecture auditée: {details['architecture']}")
    st.write(f"Contrat d'entrée partiel: {details['known_input']}")
    st.write(f"Mapping de classes: {details['known_classes']}")
    st.caption(f"Runtime détecté: {details['runtime']}")
    with st.expander("Artefacts et versions runtime audités"):
        for location in details["artifact_inventory"]:
            state = "présent" if location["present"] else "absent"
            st.write(f"{location['label']} — {state}")
            if location["files"]:
                st.caption(", ".join(location["files"]))
            if location["error"]:
                st.warning(f"Lecture impossible : {location['error']}")
        requirements = details["runtime_requirements"]
        if requirements["packages"]:
            st.dataframe(pd.DataFrame(requirements["packages"]), hide_index=True, width="stretch")
        elif requirements["error"]:
            st.caption(requirements["error"])
    st.warning("Model inference unavailable — preprocessing or input contract not validated.")
    st.caption(details["reason"])


def _render_unavailable_report(input_info: dict, modality: str, model: dict) -> None:
    st.subheader("C. Résultats de la prédiction")
    st.warning("Aucune prédiction n'a été exécutée. Aucun modèle n'est chargé pour cette entrée.")
    st.subheader("D. Rapport d'analyse")
    st.json(
        {
            "entrée": input_info,
            "modalité_déclarée": modality,
            "statut": "Prédiction indisponible — contrat du modèle non validé.",
            "classe_prédite": None,
            "scores_ou_probabilités": None,
            "modèle_utilisé": None,
            "interprétation_technique": model["reason"],
            "limites": [
                "L'inspection du fichier ne constitue pas un diagnostic médical.",
                "Aucun prétraitement de classification, masque ou localisation n'a été généré.",
                "Les modalités absentes du fichier ne sont ni déduites ni imputées.",
            ],
        }
    )


def _render_2d(model: dict) -> None:
    st.markdown("Importez une image, plusieurs images ou un ZIP. Choisissez la modalité déclarée; le format du fichier ne prouve pas qu'il s'agit d'une IRM.")
    st.caption("Formats inspectés: PNG, JPEG, TIFF. Les fichiers restent en mémoire de session.")
    modality = st.selectbox(
        "Modalité déclarée pour ces images",
        ["Sélectionner…", "IRM 2D", "Autre image 2D (modalité IRM non confirmée)"],
        key="mri_test_2d_modality",
    )
    upload_generation = st.session_state.setdefault("mri_test_upload_generation", 0)
    uploads = st.file_uploader(
        "Images 2D, masques et/ou ZIP", type=["png", "jpg", "jpeg", "tif", "tiff", "zip"],
        accept_multiple_files=True, key=f"mri_test_2d_uploads_{upload_generation}", max_upload_size=512,
    )
    if st.button(
        "Inspecter les images 2D",
        type="primary",
        disabled=not uploads or modality == "Sélectionner…",
        key="mri_test_2d_inspect",
    ):
        try:
            with st.spinner("Validation et lecture des images 2D en mémoire..."):
                result = inspect_2d_images(_uploaded_bytes(uploads))
            result["declared_modality"] = modality
            result["upload_signature"] = _upload_signature(uploads)
            st.session_state["mri_test_2d_result"] = result
            st.session_state.setdefault("mri_test_history", []).append(
                _history_entry(
                    f"Inspection · {modality}",
                    [item.name for item in uploads],
                    result["stats"]["images"] + result["stats"]["masks"],
                    sum(item.size for item in uploads),
                )
            )
            st.session_state["mri_test_history"] = st.session_state["mri_test_history"][-30:]
        except MRIFileError as exc:
            st.error(str(exc))

    result = st.session_state.get("mri_test_2d_result")
    if (
        result
        and result.get("declared_modality") == modality
        and result.get("upload_signature") == _upload_signature(uploads)
    ):
        stats = result["stats"]
        cols = st.columns(5)
        for col, label, value in zip(cols, ["Images", "Masques", "Paires exactes", "Images sans masque", "Masques sans image"],
                                     [stats["images"], stats["masks"], stats["paired"], stats["unpaired_images"], stats["unpaired_masks"]]):
            col.metric(label, value)
        if stats["unpaired_images"] or stats["unpaired_masks"]:
            st.warning("Certains fichiers n'ont pas de paire portant le même chemin relatif et le suffixe _mask.")
        if stats["dimension_mismatch"]:
            st.warning("Certaines paires ont le même nom mais des dimensions différentes.")
        rows = [{key: item[key] for key in ("name", "width", "height", "format", "mode", "channels", "is_mask", "validation")}
                for item in result["images"] + result["masks"]]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if result["images"]:
            names = [item["name"] for item in result["images"]]
            selected_name = st.selectbox("Image à prévisualiser", names, key="mri_test_2d_selected")
            selected = next(item for item in result["images"] if item["name"] == selected_name)
            pair_result = next(
                (item for item in result["pairs"] if item["image"]["name"] == selected_name), None
            )
            st.subheader("A. Informations du fichier")
            st.write(
                {
                    "Nom": selected["name"],
                    "Format": selected["format"],
                    "Dimensions": f"{selected['width']} × {selected['height']}",
                    "Canaux": selected["channels"],
                    "Modalité déclarée": modality,
                    "Statut de chargement": selected["validation"],
                }
            )
            st.subheader("B. Visualisation médicale")
            image_col, mask_col = st.columns(2)
            with image_col:
                st.image(selected["data"], caption=f"{selected['name']} · {selected['width']}×{selected['height']} · {selected['format']} · {selected['channels']} canal(aux)", width="stretch")
            with mask_col:
                if pair_result:
                    pair = pair_result["mask"]
                    st.image(pair["data"], caption=f"Masque associé · {pair['name']} · {pair['width']}×{pair['height']} · {pair['mode']}", width="stretch")
                    if not pair_result["dimensions_match"]:
                        st.warning("Les dimensions du masque ne correspondent pas à celles de l'image.")
                else:
                    st.info("Aucun masque correspondant n'a été trouvé.")
            st.info(
                "Aucun aperçu après prétraitement : le prétraitement d'entrée du classifieur n'est pas validé."
            )
            _render_unavailable_report(
                {
                    "nom": selected["name"],
                    "format": selected["format"],
                    "dimensions": [selected["width"], selected["height"]],
                    "canaux": selected["channels"],
                    "statut_chargement": selected["validation"],
                },
                modality,
                model["MRI 2D"],
            )
        if result["masks"]:
            with st.expander("Prévisualiser un masque"):
                mask_names = [item["name"] for item in result["masks"]]
                chosen = st.selectbox("Masque", mask_names, key="mri_test_2d_mask_selected")
                item = next(value for value in result["masks"] if value["name"] == chosen)
                st.image(item["data"], caption=f"{item['name']} · {item['width']}×{item['height']} · {item['mode']}", width="stretch")
    elif result:
        st.info("Les imports ou la modalité ont changé depuis l'inspection. Relancez l'inspection pour afficher le bon fichier.")
    else:
        st.caption("Aucune image 2D inspectée dans cette session.")
    _model_status("MRI 2D Model Testing", model["MRI 2D"])


def _render_3d(model: dict) -> None:
    st.markdown("Importez un volume NIfTI ou un ZIP contenant des volumes .nii/.nii.gz. Choisissez la modalité déclarée; le format NIfTI seul ne confirme pas l'origine IRM.")
    modality = st.selectbox(
        "Modalité déclarée pour ces volumes",
        ["Sélectionner…", "IRM 3D", "Autre volume NIfTI (modalité IRM non confirmée)"],
        key="mri_test_3d_modality",
    )
    upload_generation = st.session_state.setdefault("mri_test_upload_generation", 0)
    uploads = st.file_uploader(
        "Volumes NIfTI ou ZIP", type=["nii", "nii.gz", "zip"], accept_multiple_files=True,
        key=f"mri_test_3d_uploads_{upload_generation}", max_upload_size=512,
    )
    if st.button(
        "Inspecter les volumes 3D",
        type="primary",
        disabled=not uploads or modality == "Sélectionner…",
        key="mri_test_3d_inspect",
    ):
        try:
            with st.spinner("Validation et lecture des volumes NIfTI en mémoire..."):
                result = inspect_3d_volumes(_uploaded_bytes(uploads))
            result["declared_modality"] = modality
            result["upload_signature"] = _upload_signature(uploads)
            st.session_state["mri_test_3d_result"] = result
            st.session_state.setdefault("mri_test_history", []).append(
                _history_entry(
                    f"Inspection · {modality}",
                    [item.name for item in uploads],
                    len(result["volumes"]),
                    sum(item.size for item in uploads),
                )
            )
            st.session_state["mri_test_history"] = st.session_state["mri_test_history"][-30:]
        except MRIFileError as exc:
            st.error(str(exc))
    result = st.session_state.get("mri_test_3d_result")
    if (
        result
        and result.get("declared_modality") == modality
        and result.get("upload_signature") == _upload_signature(uploads)
    ):
        for error in result["errors"]:
            st.error(error)
        volumes = result["volumes"]
        if volumes:
            selected_name = st.selectbox("Volume à afficher", [item["name"] for item in volumes], key="mri_test_3d_selected")
            volume = next(item for item in volumes if item["name"] == selected_name)
            st.success("Fichier chargé et métadonnées NIfTI valides; le modèle n'a pas été validé.")
            st.subheader("A. Informations du fichier")
            cols = st.columns(5)
            cols[0].metric("Dimensions", " × ".join(map(str, volume["shape"])))
            cols[1].metric("Coupes axiales", slice_count(volume["data"], "Axial"))
            cols[2].metric(
                "Espacement des voxels",
                f"{' × '.join(f'{v:.3g}' for v in volume['spacing'])} {volume['spacing_unit']}",
            )
            cols[3].metric("Orientation", "".join(str(v or "?") for v in volume["orientation"]))
            cols[4].metric("Min / max", f"{volume['minimum']:.3g} / {volume['maximum']:.3g}")
            st.caption(
                f"Coupes disponibles — axiales: {slice_count(volume['data'], 'Axial')}, "
                f"coronales: {slice_count(volume['data'], 'Coronal')}, "
                f"sagittales: {slice_count(volume['data'], 'Sagittal')}."
            )
            st.caption(f"{volume['finite_voxels']:,} voxels finis · le rééchantillonnage du modèle n'est pas appliqué.")
            st.subheader("B. Visualisation médicale")
            plane = st.selectbox("Plan", ["Axial", "Coronal", "Sagittal"], key="mri_test_3d_plane")
            maximum = slice_count(volume["data"], plane) - 1
            index = st.slider("Coupe", min_value=0, max_value=maximum, value=maximum // 2, key=f"mri_test_3d_slice_{plane}_{selected_name}")
            image = slice_to_uint8(volume_slice(volume["data"], plane, index))
            st.image(image, caption=f"{plane} · coupe {index + 1}/{maximum + 1}", clamp=True, width="stretch")
            st.caption(
                f"Visualisation RAS: {volume['canonical_shape']} voxels · espacement "
                f"{' × '.join(f'{v:.3g}' for v in volume['canonical_spacing'])} "
                f"{volume['canonical_spacing_unit']}. "
                "Le contraste d'affichage est ajusté aux percentiles 0,5–99,5; ce n'est pas un prétraitement d'inférence."
            )
            st.info(
                "Aucun volume après prétraitement : l'alignement, le rééchantillonnage, la normalisation "
                "et la construction des canaux du classifieur ne sont pas validés."
            )
            _render_unavailable_report(
                {
                    "nom": volume["name"],
                    "format": ".nii ou .nii.gz",
                    "dimensions": list(volume["shape"]),
                    "espacement_voxel": list(volume["spacing"]),
                    "orientation": list(volume["orientation"]),
                    "valeurs_min_max": [volume["minimum"], volume["maximum"]],
                    "statut_chargement": volume["validation"],
                },
                modality,
                model["MRI 3D"],
            )
    elif result:
        st.info("Les imports ou la modalité ont changé depuis l'inspection. Relancez l'inspection pour afficher le bon fichier.")
    else:
        st.caption("Aucun volume 3D inspecté dans cette session.")
    _model_status("MRI 3D Model Testing", model["MRI 3D"])


def render_mri_dataset_testing() -> None:
    st.title("MRI Dataset Testing")
    st.markdown(
        "Import, inspection et visualisation locale. Une prédiction n'est affichée que lorsqu'un modèle "
        "et tout son contrat d'entrée sont validés."
    )
    model = model_compatibility(str(ROOT))
    tab2d, tab3d = st.tabs(["MRI 2D Testing", "MRI 3D Testing"])
    with tab2d:
        _render_2d(model)
    with tab3d:
        _render_3d(model)
    history = st.session_state.get("mri_test_history", [])
    with st.expander(f"Historique des fichiers testés pendant cette session ({len(history)})"):
        if history:
            st.dataframe(pd.DataFrame(history), hide_index=True, width="stretch")
        else:
            st.caption("Aucun fichier testé.")
        st.caption("L'historique conserve uniquement noms, compteurs, tailles et horodatages. Les contenus ne sont pas écrits sur disque.")
        if st.button("Effacer l'historique et les aperçus", key="mri_test_clear_session"):
            st.session_state.pop("mri_test_history", None)
            st.session_state.pop("mri_test_2d_result", None)
            st.session_state.pop("mri_test_3d_result", None)
            st.session_state["mri_test_upload_generation"] = st.session_state.get("mri_test_upload_generation", 0) + 1
            st.rerun()
