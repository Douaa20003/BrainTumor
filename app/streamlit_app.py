"""CPU-friendly Streamlit demo; real model files are optional."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="BrainTumor AI", layout="wide")
    st.title("BrainTumor AI")
    st.warning("Prototype académique : ce logiciel ne fournit pas un diagnostic médical.")
    st.sidebar.header("Navigation")
    page = st.sidebar.radio("Page", ["Accueil", "Chargement IRM", "Documentation"])
    if page == "Accueil":
        st.markdown("Segmentation multimodale des tumeurs cérébrales sur IRM.")
        st.info("Les modèles non entraînés ou absents sont signalés explicitement.")
    elif page == "Chargement IRM":
        uploaded = st.file_uploader("Importer un volume NIfTI", type=["nii", "gz"])
        if uploaded is None:
            st.info("Aucun fichier chargé.")
        else:
            st.success(f"Fichier reçu : {uploaded.name}")
            st.caption("Le traitement complet sera activé avec les dépendances médicales installées.")
    else:
        st.header("Documentation")
        st.write("WT, TC et ET sont des régions dérivées et peuvent se chevaucher.")
        st.write("Les performances affichées doivent provenir d'une évaluation réelle.")


if __name__ == "__main__":
    main()
