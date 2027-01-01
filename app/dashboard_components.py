"""Presentation helpers for the authenticated research dashboard."""

from __future__ import annotations

from datetime import date, datetime
from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from brain_tumor_ai.services.dataset_statistics import collect_dataset_statistics

_MONTHS_FR = (
    "janvier", "février", "mars", "avril", "mai", "juin",
    "juillet", "août", "septembre", "octobre", "novembre", "décembre",
)

_ICONS = {
    "document": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 3.75h7l4 4v12.5H7a2 2 0 0 1-2-2v-12.5a2 2 0 0 1 2-2Z"/><path d="M14 3.75v4h4M8.5 12h7M8.5 15.5h7"/></svg>',
    "conversation": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4.5 5.75h15v10h-8l-4.5 3v-3h-2.5Z"/><path d="M8 9.5h8M8 12.5h5"/></svg>',
    "analysis": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 1.65 5.35L19 10l-5.35 1.65L12 17l-1.65-5.35L5 10l5.35-1.65Z"/><path d="m19 15 .8 2.2L22 18l-2.2.8L19 21l-.8-2.2L16 18l2.2-.8Z"/></svg>',
    "users": '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="9" cy="8" r="3"/><path d="M3.75 19v-1.25a5.25 5.25 0 0 1 10.5 0V19ZM16 5.5a3 3 0 0 1 0 5.75M17 14a4.25 4.25 0 0 1 3.25 4.13V19"/></svg>',
    "datasets": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 5.75A2.75 2.75 0 0 1 6.75 3H10l2 2h5.25A2.75 2.75 0 0 1 20 7.75v9.5A2.75 2.75 0 0 1 17.25 20h-10.5A2.75 2.75 0 0 1 4 17.25Z"/><path d="M4 8h16"/></svg>',
    "mri2d": '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3.5" y="4" width="17" height="16" rx="2"/><circle cx="12" cy="12" r="4.25"/><path d="M12 7.75v8.5M7.75 12h8.5"/></svg>',
    "mri3d": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="m12 3 8 4.5v9L12 21l-8-4.5v-9Z"/><path d="m4.5 7.75 7.5 4.5 7.5-4.5M12 12.25V21"/></svg>',
    "genomics": '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 3c0 9 12 9 12 18M18 3c0 9-12 9-12 18M7 6h10M6 12h12M7 18h10"/></svg>',
    "modalities": '<svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="4" width="8" height="7" rx="1.5"/><rect x="13" y="4" width="8" height="7" rx="1.5"/><rect x="3" y="13" width="8" height="7" rx="1.5"/><rect x="13" y="13" width="8" height="7" rx="1.5"/></svg>',
}

_CHART_CONFIG = {
    "background": "#FFFFFF",
    "view": {"stroke": "transparent"},
    "axis": {
        "domainColor": "#E5EAF1",
        "gridColor": "#EEF2F7",
        "labelColor": "#718096",
        "titleColor": "#718096",
    },
}

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@st.cache_data(show_spinner=False)
def _cached_dataset_statistics(project_root: str) -> dict:
    return collect_dataset_statistics(project_root)


def _week_delta(trend: dict[str, int] | None, total: int) -> str:
    if not total:
        return "Pas encore d’historique"
    if not trend:
        return "Aucune évolution disponible"
    delta = trend["current"] - trend["previous"]
    if delta > 0:
        return f"+{delta} vs les 7 jours précédents"
    if delta < 0:
        return f"{delta} vs les 7 jours précédents"
    return "Stable vs les 7 jours précédents"


def _cards(metrics: dict, is_admin: bool) -> str:
    users = metrics["users"]
    user_value = f'{users["total"]:,}'.replace(",", " ") if users is not None else "—"
    if users is None:
        user_caption = "Indicateur réservé aux administrateurs"
    else:
        active_noun = "compte actif" if users["active"] == 1 else "comptes actifs"
        total_noun = "compte" if users["total"] == 1 else "comptes"
        user_caption = (
            f'{users["active"]:,} {active_noun} sur {users["total"]:,} {total_noun}'
        ).replace(",", " ")
    document_value = "—" if metrics["documents"] is None else f'{metrics["documents"]:,}'.replace(",", " ")
    document_caption = (
        "Non suivis dans la base de données"
        if metrics["documents"] is None
        else "Documents enregistrés dans votre espace"
    )
    completed = sum(
        count
        for status, count in metrics["analysis_statuses"].items()
        if status.casefold() in {"completed", "complete", "success"}
    )
    failed = sum(
        count
        for status, count in metrics["analysis_statuses"].items()
        if status.casefold() in {"failed", "error"}
    )
    analysis_caption = f"{completed} terminées · {failed} échouées"
    conversation_caption = (
        f'{metrics["recent_conversations"]} actives sur 7 jours · '
        f'{_week_delta(metrics["trends"]["conversations"], metrics["conversations"])}'
    )
    entries = [
        ("Documents", document_value, "document", document_caption, "muted"),
        (
            "Conversations",
            str(metrics["conversations"]),
            "conversation",
            conversation_caption,
            "blue",
        ),
        (
            "Analyses IA",
            str(metrics["analyses"]),
            "analysis",
            f"{analysis_caption} · {_week_delta(metrics['trends']['analyses'], metrics['analyses'])}",
            "green",
        ),
        ("Utilisateurs", user_value, "users", user_caption, "violet"),
    ]
    cards = []
    for title, value, icon_name, caption, tone in entries:
        cards.append(
            f'<article class="dashboard-card {tone}">'
            f'<div class="dashboard-card-top"><span>{escape(title)}</span>'
            f'<span class="dashboard-icon">{_ICONS[icon_name]}</span></div>'
            f'<div class="dashboard-card-value">{escape(value)}</div>'
            f'<div class="dashboard-card-caption">{escape(caption)}</div>'
            "</article>"
        )
    scope = "Vue globale de la plateforme" if is_admin else "Votre espace de recherche"
    return (
        '<style>'
        ".dashboard-cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:16px;margin:12px 0 28px}"
        ".dashboard-card{background:#fff;border:1px solid #E5EAF1;border-radius:14px;padding:18px 19px;min-height:152px;"
        "box-shadow:0 2px 8px rgba(23,43,77,.035);transition:transform .18s ease,box-shadow .18s ease}"
        ".dashboard-card:hover{transform:translateY(-2px);box-shadow:0 7px 18px rgba(23,43,77,.075)}"
        ".dashboard-card-top{display:flex;align-items:center;justify-content:space-between;color:#718096;font-size:.88rem;font-weight:600}"
        ".dashboard-icon{width:36px;height:36px;border-radius:10px;display:grid;place-items:center}"
        ".dashboard-icon svg{width:20px;height:20px;fill:none;stroke:currentColor;stroke-width:1.65;stroke-linecap:round;stroke-linejoin:round}"
        ".dashboard-card.blue .dashboard-icon{background:#EFF6FF;color:#2563EB}"
        ".dashboard-card.green .dashboard-icon{background:#ECFDF3;color:#16804A}"
        ".dashboard-card.violet .dashboard-icon{background:#F3F0FF;color:#6D5BD0}"
        ".dashboard-card.muted .dashboard-icon{background:#F1F4F8;color:#718096}"
        ".dashboard-card-value{font-size:1.9rem;line-height:1.2;font-weight:680;letter-spacing:-.04em;color:#172033;margin:13px 0 7px}"
        ".dashboard-card-caption{font-size:.77rem;line-height:1.45;color:#718096}"
        ".dashboard-section-title{font-size:1.13rem;font-weight:650;color:#172033;margin:0 0 3px}"
        ".dashboard-section-caption{font-size:.82rem;color:#718096;margin:0 0 14px}"
        ".dashboard-chart-panel{height:100%;background:#fff;border:1px solid #E5EAF1;border-radius:14px;padding:18px 20px;box-shadow:0 2px 8px rgba(23,43,77,.03)}"
        ".dashboard-empty{background:#F8FAFC;border:1px dashed #D7DFEA;border-radius:12px;padding:22px;color:#718096;text-align:center;font-size:.9rem}"
        ".dashboard-date{color:#718096;text-align:right;font-size:.84rem;margin:.25rem 0}"
        "@media(max-width:980px){.dashboard-cards{grid-template-columns:repeat(2,minmax(0,1fr))}}"
        "@media(max-width:560px){.dashboard-cards{grid-template-columns:1fr;gap:10px}.dashboard-card{min-height:132px;padding:15px}.dashboard-date{text-align:left}}"
        "@media(prefers-reduced-motion:reduce){.dashboard-card,.dashboard-quick-card{transition:none}}"
        "</style>"
        f'<div class="dashboard-cards" aria-label="{escape(scope)}">{ "".join(cards) }</div>'
    )


def _activity_frame(activity: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(activity)
    if frame.empty:
        return frame
    frame["day"] = pd.to_datetime(frame["day"], errors="coerce")
    frame["n"] = pd.to_numeric(frame["n"], errors="coerce").fillna(0)
    frame = frame.dropna(subset=["day"])
    if frame.empty:
        return frame
    frame = frame.pivot(index="day", columns="kind", values="n").fillna(0)
    dates = pd.date_range(end=pd.Timestamp.now().normalize(), periods=30, freq="D")
    frame = frame.reindex(dates, fill_value=0)
    frame.index.name = "Date"
    return frame


def _render_activity_chart(activity: pd.DataFrame) -> None:
    chart_data = activity.rename_axis("Date").reset_index().melt(
        id_vars="Date", var_name="activité", value_name="nombre"
    )
    spec = {
        "config": _CHART_CONFIG,
        "mark": {"type": "line", "point": {"filled": True, "size": 28}, "strokeWidth": 2},
        "encoding": {
            "x": {
                "field": "Date",
                "type": "temporal",
                "axis": {"title": None, "format": "%d %b", "labelAngle": 0, "tickCount": 5},
            },
            "y": {
                "field": "nombre",
                "type": "quantitative",
                "axis": {"title": "Activités", "tickMinStep": 1},
            },
            "color": {
                "field": "activité",
                "type": "nominal",
                "scale": {"domain": ["Analyses", "Conversations"], "range": ["#55A98B", "#2563EB"]},
                "legend": {"orient": "bottom"},
            },
            "tooltip": [
                {"field": "Date", "type": "temporal", "title": "Date"},
                {"field": "activité", "type": "nominal", "title": "Activité"},
                {"field": "nombre", "type": "quantitative", "title": "Nombre"},
            ],
        },
    }
    st.vega_lite_chart(chart_data, spec=spec, width="stretch", height=245, theme=None)


def _render_donut(metrics: dict) -> None:
    values = [
        {"activité": "Conversations", "nombre": metrics["conversations"]},
        {"activité": "Analyses IA", "nombre": metrics["analyses"]},
    ]
    total = sum(item["nombre"] for item in values)
    if total == 0:
        st.markdown(
            '<div class="dashboard-empty">Aucune conversation ou analyse enregistrée pour cette période.</div>',
            unsafe_allow_html=True,
        )
        return
    spec = {
        "config": _CHART_CONFIG,
        "mark": {"type": "arc", "innerRadius": 64, "stroke": "#FFFFFF", "strokeWidth": 3},
        "encoding": {
            "theta": {"field": "nombre", "type": "quantitative", "stack": True},
            "color": {
                "field": "activité",
                "type": "nominal",
                "scale": {"domain": ["Conversations", "Analyses IA"], "range": ["#2563EB", "#55A98B"]},
                "legend": None,
            },
            "tooltip": [
                {"field": "activité", "type": "nominal", "title": "Activité"},
                {"field": "nombre", "type": "quantitative", "title": "Nombre"},
            ],
        },
        "view": {"stroke": None},
    }
    st.vega_lite_chart(pd.DataFrame(values), spec=spec, width="stretch", height=235, theme=None)
    legend = []
    for item in values:
        percent = item["nombre"] / total * 100
        legend.append(
            f'<div class="dashboard-legend-item"><span>{escape(item["activité"])}</span>'
            f'<strong>{item["nombre"]} · {percent:.1f} %</strong></div>'
        )
    st.markdown(
        '<style>.dashboard-legend-item{display:flex;justify-content:space-between;gap:12px;padding:6px 2px;'
        'font-size:.82rem;color:#718096}.dashboard-legend-item strong{color:#172033;font-weight:600}</style>'
        + "".join(legend)
        + '<p class="dashboard-section-caption" style="margin-top:8px">Documents exclus : ils ne sont pas suivis dans le système actuel.</p>',
        unsafe_allow_html=True,
    )


def _count_label(value: int | None) -> str:
    if value is None:
        return "Non disponible"
    return f"{value:,}".replace(",", " ")


def _formats_label(formats: dict[str, int]) -> str:
    if not formats:
        return "Non disponible"
    return " · ".join(f"{name} ({count})" for name, count in formats.items())


def _dataset_kpi_cards(stats: dict) -> str:
    totals = stats["totals"]
    entries = [
        ("Datasets détectés", totals["datasets_detected"], "datasets", "Sources brutes disponibles", "blue"),
        ("Patients uniques", totals["unique_patients"], "users", totals["unique_patients_note"], "violet"),
        ("Images IRM 2D", totals["images_2d"], "mri2d", "Masques exclus du nombre d’images", "blue"),
        ("Volumes IRM 3D", totals["volumes_3d"], "mri3d", "NIfTI valides uniquement", "green"),
        ("Fichiers génomiques", totals["genomic_files"], "genomics", "Exports de modèles exclus", "muted"),
        ("Modalités disponibles", totals["modalities_available"], "modalities", "IRM 2D · IRM 3D · génomique", "green"),
    ]
    cards = []
    for title, value, icon_name, caption, tone in entries:
        cards.append(
            f'<article class="dashboard-card {tone}">'
            f'<div class="dashboard-card-top"><span>{escape(title)}</span>'
            f'<span class="dashboard-icon">{_ICONS[icon_name]}</span></div>'
            f'<div class="dashboard-card-value">{escape(_count_label(value))}</div>'
            f'<div class="dashboard-card-caption">{escape(caption)}</div>'
            "</article>"
        )
    return (
        '<style>.dataset-kpis.dashboard-cards{grid-template-columns:repeat(3,minmax(0,1fr))}'
        '@media(max-width:980px){.dataset-kpis.dashboard-cards{grid-template-columns:repeat(2,minmax(0,1fr))}}'
        '@media(max-width:560px){.dataset-kpis.dashboard-cards{grid-template-columns:1fr}}</style>'
        f'<div class="dashboard-cards dataset-kpis" aria-label="Statistiques des datasets">'
        f'{"".join(cards)}</div>'
    )


def _dataset_table(stats: dict) -> list[dict[str, str]]:
    rows = []
    for dataset in stats["datasets"]:
        if dataset["id"] == "lgg_2d":
            image_volume = _count_label(dataset["images"])
        elif dataset["id"] == "mri_3d":
            image_volume = _count_label(dataset["volumes"])
        else:
            image_volume = "N/A"
        rows.append(
            {
                "Dataset": dataset["name"],
                "Modalité": dataset["modality"],
                "Patients": _count_label(dataset["patients"]),
                "Images / volumes": image_volume,
                "Fichiers": _count_label(dataset["files"]),
                "Formats": _formats_label(dataset["formats"]),
                "Source brute": dataset["raw_scope"],
                "Exports dérivés": _count_label(dataset["exports"]["file_count"]),
                "Statut": dataset["status"],
            }
        )
    return rows


def _render_dataset_details(dataset: dict) -> None:
    with st.expander(f"{dataset['name']} · {dataset['status']}"):
        if dataset["raw_available"] and dataset["raw_scope"] == "externe":
            st.success("Source brute disponible hors du projet; les fichiers n'ont pas été déplacés.")
        elif dataset["raw_available"] and dataset["status"] == "Intégré":
            st.success("Dataset détecté dans les données brutes; ce statut ne signifie pas que le modèle est opérationnel.")
        elif not dataset["raw_available"] and dataset["exports"]["available"]:
            st.info("Aucune donnée brute détectée; seuls des exports dérivés ou artefacts sont présents.")
        elif not dataset["raw_available"]:
            st.info("Aucun fichier source brut reconnu.")
        else:
            st.warning("Données détectées, mais certains fichiers, identifiants ou protocoles restent à valider.")

        st.caption(f"Source : {dataset['source']}")
        st.caption(f"Chemin des données brutes : {dataset['raw_path']}")
        st.caption(dataset["integration_scope"])
        st.caption(dataset["patient_note"])
        st.caption(f"Statut d'inférence : {dataset['inference_status']}")

        if dataset["id"] == "lgg_2d":
            columns = st.columns(4)
            columns[0].metric("Patients avec images", _count_label(dataset["patients_with_images"]))
            columns[1].metric("Images IRM", _count_label(dataset["images"]))
            columns[2].metric("Masques", _count_label(dataset["masks"]))
            columns[3].metric("Fichiers", _count_label(dataset["files"]))
            st.write(f"Paires image/masque : {_count_label(dataset['paired_images'])}")
            st.write(f"Images sans masque : {_count_label(dataset['unpaired_images'])}")
            st.write(f"Masques sans image : {_count_label(dataset['unpaired_masks'])}")
            if dataset["image_dimensions"]:
                st.caption(
                    "Dimensions images : "
                    + " · ".join(
                        f"{' × '.join(str(value) for value in item['shape'])} ({item['count']})"
                        for item in dataset["image_dimensions"]
                    )
                )
            if dataset["mask_dimensions"]:
                st.caption(
                    "Dimensions masques : "
                    + " · ".join(
                        f"{' × '.join(str(value) for value in item['shape'])} ({item['count']})"
                        for item in dataset["mask_dimensions"]
                    )
                )
            if dataset["image_modes"]:
                st.caption(f"Canaux / modes image : {dataset['image_modes']}")
            if dataset["mask_modes"]:
                st.caption(f"Canaux / modes masque : {dataset['mask_modes']}")
        elif dataset["id"] == "mri_3d":
            columns = st.columns(3)
            columns[0].metric("Patients", _count_label(dataset["patients"]))
            columns[1].metric("Volumes NIfTI 3D", _count_label(dataset["volumes"]))
            columns[2].metric("Fichiers NIfTI", _count_label(dataset["files"]))
            dimensions = dataset["dimensions"]
            if dimensions:
                st.write(
                    "Dimensions détectées : "
                    + " · ".join(
                        f"{' × '.join(str(value) for value in item['shape'])} ({item['count']})"
                        for item in dimensions
                    )
                )
            else:
                st.write("Dimensions : Non disponible")
        else:
            columns = st.columns(4)
            columns[0].metric("Patients identifiés", _count_label(dataset["patients"]))
            columns[1].metric("Fichiers génomiques", _count_label(dataset["files"]))
            columns[2].metric("Variables hors identifiants", _count_label(dataset["variables"]))
            columns[3].metric(
                "Types confirmés",
                " · ".join(dataset["data_types"]) if dataset["data_types"] else "Non disponible",
            )

        st.caption(f"Formats détectés : {_formats_label(dataset['formats'])}")
        exports = dataset["exports"]
        st.markdown("**Exports dérivés et checkpoints (hors statistiques brutes)**")
        st.caption(f"Répertoire d'exports : {exports['directory']}")
        export_columns = st.columns(3)
        export_columns[0].metric("Fichiers exportés", exports["file_count"])
        export_columns[1].metric("Checkpoints exportés", len(exports["exported_checkpoints"]))
        export_columns[2].metric("Modèles sérialisés", len(exports["serialized_models"]))
        if exports["tables"]:
            table_rows = [
                {
                    "Fichier dérivé": table["file"],
                    "Lignes": table.get("rows", "Non disponible"),
                    "Colonnes": table.get("columns", "Non disponible"),
                    "Identifiants distincts": table.get("unique_identifiers", "Non inspectés"),
                    "Erreur": table.get("error", ""),
                }
                for table in exports["tables"]
            ]
            st.dataframe(table_rows, hide_index=True, width="stretch")
        if exports["patient_records"]:
            patient_records = exports["patient_records"]
            if "error" in patient_records:
                st.warning(patient_records["error"])
            else:
                st.caption(
                    f"Table {patient_records['file']} : {patient_records['rows']} lignes, "
                    f"{patient_records['unique_identifiers']} identifiants distincts "
                    f"dans « {patient_records['identifier_column']} »."
                )
        if exports["source_checkpoints"]:
            st.caption(
                "Checkpoints source : "
                + ", ".join(exports["source_checkpoints"])
                + f" · {exports['source_checkpoint_directory']}"
            )
        if exports["selected_feature_counts"]:
            st.caption(
                "Features sélectionnées par cible : "
                + " · ".join(
                    f"{target} ({count})"
                    for target, count in sorted(exports["selected_feature_counts"].items())
                )
            )
        if exports["error"]:
            st.warning(exports["error"])
        for error in dataset["errors"]:
            st.warning(error)


def _render_dataset_statistics(stats: dict) -> None:
    st.markdown('<h2 class="dashboard-section-title" style="margin-top:30px">Datasets de recherche</h2>', unsafe_allow_html=True)
    scanned_at = datetime.fromisoformat(stats["scanned_at"]).astimezone()
    st.markdown(
        f'<p class="dashboard-section-caption">Inventaire des sources brutes configurées; '
        f'exports dérivés et checkpoints inventoriés séparément · actualisé le '
        f'{escape(scanned_at.strftime("%d/%m/%Y à %H:%M:%S %Z"))}</p>',
        unsafe_allow_html=True,
    )
    if not stats["raw_root_exists"]:
        st.warning("Le dossier data/raw est absent ou inaccessible; aucun dataset local ne peut être confirmé.")
    for error in stats["scan_errors"]:
        st.warning(error)
    if stats["unclassified_files"]:
        st.info(
            f"{stats['unclassified_files']} fichier(s) de data/raw n'ont pas été attribués "
            "à un dataset reconnu et sont exclus des statistiques."
        )

    st.markdown(_dataset_kpi_cards(stats), unsafe_allow_html=True)
    st.markdown('<h3 class="dashboard-section-title">Comparatif des datasets</h3>', unsafe_allow_html=True)
    st.dataframe(_dataset_table(stats), hide_index=True, width="stretch")

    patient_rows = [
        {"Dataset": dataset["name"], "Patients identifiés": dataset["patients"]}
        for dataset in stats["datasets"]
        if dataset["patients"] is not None
    ]
    modality_rows = [
        {"Modalité": "IRM 2D", "Éléments": stats["totals"]["images_2d"]},
        {"Modalité": "IRM 3D", "Éléments": stats["totals"]["volumes_3d"]},
        {"Modalité": "Génomique", "Éléments": stats["totals"]["genomic_files"]},
    ]
    modality_rows = [row for row in modality_rows if row["Éléments"] is not None]
    comparison_rows = [
        {"Type": "Images IRM 2D", "Fichiers / volumes": stats["totals"]["images_2d"]},
        {"Type": "Masques 2D", "Fichiers / volumes": _dataset_value(stats, "lgg_2d", "masks")},
        {"Type": "Volumes IRM 3D", "Fichiers / volumes": stats["totals"]["volumes_3d"]},
        {"Type": "Fichiers génomiques", "Fichiers / volumes": stats["totals"]["genomic_files"]},
    ]
    comparison_rows = [row for row in comparison_rows if row["Fichiers / volumes"] is not None]
    status_counts = (
        pd.Series([dataset["status"] for dataset in stats["datasets"]])
        .value_counts()
        .rename_axis("Statut")
        .to_frame("Datasets")
    )

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.markdown("**Patients par dataset**")
        if patient_rows:
            st.bar_chart(pd.DataFrame(patient_rows).set_index("Dataset"), width="stretch")
        else:
            st.markdown(
                '<div class="dashboard-empty">Non disponible : aucun identifiant patient fiable n’a été détecté.</div>',
                unsafe_allow_html=True,
            )
    with chart_columns[1]:
        st.markdown("**Répartition par modalité**")
        st.caption("Images, volumes et fichiers sont des unités différentes; aucun patient n’est additionné ici.")
        if modality_rows:
            st.bar_chart(pd.DataFrame(modality_rows).set_index("Modalité"), width="stretch")
        else:
            st.markdown(
                '<div class="dashboard-empty">Aucune donnée brute détectée pour construire ce graphique.</div>',
                unsafe_allow_html=True,
            )

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.markdown("**Comparaison des images, masques, volumes et fichiers**")
        if comparison_rows:
            st.bar_chart(pd.DataFrame(comparison_rows).set_index("Type"), width="stretch")
        else:
            st.markdown(
                '<div class="dashboard-empty">Aucun fichier brut reconnu.</div>',
                unsafe_allow_html=True,
            )
    with chart_columns[1]:
        st.markdown("**Disponibilité des datasets**")
        st.bar_chart(status_counts, width="stretch")

    st.markdown('<h3 class="dashboard-section-title">Détails par dataset</h3>', unsafe_allow_html=True)
    for dataset in stats["datasets"]:
        _render_dataset_details(dataset)
    st.caption(stats["excluded_sources"])


def _render_analysis_statistics(metrics: dict, is_admin: bool) -> None:
    st.markdown(
        '<h2 class="dashboard-section-title" style="margin-top:30px">Analyses médicales enregistrées</h2>',
        unsafe_allow_html=True,
    )
    modality_counts = metrics["analysis_by_modality"]
    mri_modalities = {"irm 2d", "mri 2d", "irm 3d", "mri 3d"}
    mri_analysis_count = sum(
        item["analyses"]
        for item in modality_counts
        if item["modality"].casefold() in mri_modalities
    )
    columns = st.columns(3)
    columns[0].metric("Analyses IRM enregistrées", _count_label(mri_analysis_count))
    columns[1].metric("Images IRM 2D avec sortie", _count_label(metrics["mri_images_analyzed"]))
    columns[2].metric("Volumes IRM 3D avec sortie", _count_label(metrics["mri_volumes_analyzed"]))

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.markdown("**Analyses par modalité**")
        if modality_counts:
            frame = pd.DataFrame(modality_counts).rename(
                columns={"modality": "Modalité", "analyses": "Analyses"}
            )
            st.dataframe(frame, hide_index=True, width="stretch")
        else:
            st.markdown(
                '<div class="dashboard-empty">Aucune analyse enregistrée.</div>',
                unsafe_allow_html=True,
            )
    with chart_columns[1]:
        st.markdown("**Répartition des classes réellement prédites**")
        class_distribution = metrics["predicted_class_distribution"]
        if class_distribution:
            frame = pd.DataFrame(class_distribution)
            frame["Modalité · classe"] = frame["modality"] + " · " + frame["class"]
            st.bar_chart(
                frame.set_index("Modalité · classe")[["count"]].rename(
                    columns={"count": "Prédictions"}
                ),
                width="stretch",
            )
            st.dataframe(
                frame.rename(
                    columns={"modality": "Modalité", "class": "Classe", "count": "Prédictions"}
                )[["Modalité", "Classe", "Prédictions"]],
                hide_index=True,
                width="stretch",
            )
        else:
            st.markdown(
                '<div class="dashboard-empty">Aucune classe issue d’une prédiction enregistrée.</div>',
                unsafe_allow_html=True,
            )

    st.markdown("**Historique des analyses**")
    if metrics["analysis_history"]:
        rows = [
            {
                "Modalité": item["modality"],
                "Modèle": item["model"],
                "Date et heure": item["created_at"],
                "Statut": item["status"],
                "Utilisateur": item["user_email"] if is_admin else "Vous",
            }
            for item in metrics["analysis_history"]
        ]
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.markdown(
            '<div class="dashboard-empty">Aucune analyse médicale n’a été enregistrée.</div>',
            unsafe_allow_html=True,
        )
    for error in metrics["analysis_data_errors"]:
        st.warning(error)


def _dataset_value(stats: dict, dataset_id: str, key: str) -> int | None:
    return next(dataset[key] for dataset in stats["datasets"] if dataset["id"] == dataset_id)


def _navigate(destination: str, *, new_conversation: bool = False) -> None:
    st.session_state["dashboard_page"] = destination
    if new_conversation:
        st.session_state["dashboard_start_new_conversation"] = True


def render_dashboard(
    metrics: dict,
    *,
    display_name: str,
    is_admin: bool,
    models: list[dict],
    tcga_status: dict,
) -> None:
    today = date.today()
    date_label = f"{today.day} {_MONTHS_FR[today.month - 1]} {today.year}"
    left, right = st.columns([3.3, 1])
    with left:
        st.title("Dashboard")
        st.markdown("Vue globale de votre espace de recherche et d’analyse médicale")
        st.markdown(f"#### Bonjour, {escape(display_name)}")
    with right:
        st.markdown(f'<p class="dashboard-date">{escape(date_label)}</p>', unsafe_allow_html=True)
        if st.button("Actualiser", icon=":material/refresh:", width="stretch", key="dashboard_refresh"):
            _cached_dataset_statistics.clear()
            st.rerun()

    st.markdown(_cards(metrics, is_admin), unsafe_allow_html=True)
    chart_col, distribution_col = st.columns([1.45, 1], gap="medium")
    with chart_col.container(border=True):
        st.markdown('<h2 class="dashboard-section-title">Activité de la plateforme</h2>', unsafe_allow_html=True)
        scope = "Toutes les activités enregistrées" if is_admin else "Activité enregistrée pour votre compte"
        st.markdown(f'<p class="dashboard-section-caption">{escape(scope)} · 30 derniers jours</p>', unsafe_allow_html=True)
        activity = _activity_frame(metrics["activity_by_day"])
        if activity.empty or not activity.to_numpy().sum():
            st.markdown(
                '<div class="dashboard-empty">Aucune activité enregistrée au cours des 30 derniers jours.</div>',
                unsafe_allow_html=True,
            )
        else:
            _render_activity_chart(activity)
    with distribution_col.container(border=True):
        st.markdown('<h2 class="dashboard-section-title">Répartition des activités</h2>', unsafe_allow_html=True)
        st.markdown('<p class="dashboard-section-caption">Sur les enregistrements disponibles</p>', unsafe_allow_html=True)
        _render_donut(metrics)

    _render_analysis_statistics(metrics, is_admin)

    with st.spinner("Inventaire des datasets bruts..."):
        dataset_stats = _cached_dataset_statistics(str(PROJECT_ROOT))
    _render_dataset_statistics(dataset_stats)

    st.markdown('<h2 class="dashboard-section-title" style="margin-top:26px">Activité récente</h2>', unsafe_allow_html=True)
    if metrics["recent_activity"]:
        rows = [
            {
                "Activité": item["name"] or item["kind"],
                "Type": item["kind"],
                "Utilisateur": item["user_email"] if is_admin else "Vous",
                "Date et heure": item["created_at"],
                "Statut": item["status"],
            }
            for item in metrics["recent_activity"]
        ]
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.markdown(
            '<div class="dashboard-empty">Aucune activité pour le moment. Vos conversations et analyses enregistrées apparaîtront ici.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<h2 class="dashboard-section-title" style="margin-top:26px">Accès rapide</h2>', unsafe_allow_html=True)
    st.markdown('<p class="dashboard-section-caption">Accédez directement aux outils disponibles dans votre espace.</p>', unsafe_allow_html=True)
    shortcuts = [
        ("Importer un document", "Assistant", "Joindre un fichier texte à une question"),
        ("Nouvelle conversation", "Assistant", "Démarrer un nouvel échange", True),
        ("Consulter les documents", "Historique", "Rapports JSON enregistrés"),
        ("Accéder aux analyses IA", "Analyser", "Ouvrir les modes d’analyse disponibles"),
    ]
    columns = st.columns(2)
    for index, shortcut in enumerate(shortcuts):
        label, destination, description = shortcut[:3]
        new_conversation = len(shortcut) == 4 and shortcut[3]
        with columns[index % 2].container(border=True, key=f"dashboard_quick_card_{index}"):
            st.markdown(f"**{label}**")
            st.caption(description)
            st.button(
                "Ouvrir",
                key=f"dashboard_shortcut_{index}",
                width="stretch",
                on_click=_navigate,
                args=(destination,),
                kwargs={"new_conversation": new_conversation},
            )

    st.markdown('<h2 class="dashboard-section-title" style="margin-top:26px">Disponibilité des modèles</h2>', unsafe_allow_html=True)
    model_columns = st.columns(3)
    for column, model in zip(model_columns, models):
        with column.container(border=True):
            st.markdown(f"**{escape(model['name'])}**")
            st.caption(f"{len(model['files'])} artefact(s) · {'présents' if model['available'] else 'absents'}")
            if model["name"] in {"IRM 2D", "IRM 3D"}:
                st.warning("Inférence désactivée : architecture et prétraitement non validés.")
            elif model["name"] == "TCGA" and tcga_status["available"]:
                st.warning("Artefacts disponibles; contrat d'inférence et données d'entrée à valider.")
            elif model["name"] == "TCGA":
                st.warning("Artefacts TCGA présents; runtime ou contrat non prêt.")
                st.caption(tcga_status["reason"])
            else:
                st.info("Inférence non disponible dans cet environnement.")
