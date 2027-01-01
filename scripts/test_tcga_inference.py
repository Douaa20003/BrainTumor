from __future__ import annotations

import argparse
import csv
import json
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[1]
TCGA = ROOT / "models" / "exported" / "tcga"
TARGETS = {
    "IDH": ("idh_model.joblib", "idh_encoder.joblib"),
    "MGMT": ("mgmt_model.joblib", "mgmt_encoder.joblib"),
    "GRADE": ("grade_model.joblib", "grade_encoder.joblib"),
}


class ValidationError(RuntimeError):
    pass


def installed_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "absent"


def load_requirements() -> dict[str, str]:
    expected = {}
    for line in (TCGA / "requirements_tcga.txt").read_text(encoding="utf-8").splitlines():
        package, separator, required = line.partition("==")
        if separator:
            expected[package.strip()] = required.strip()
    return expected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Valide et teste les prédictions des trois pipelines TCGA exportés."
    )
    parser.add_argument("--input", required=True, type=Path, help="CSV de nouveaux patients.")
    args = parser.parse_args()

    for package, expected in load_requirements().items():
        actual = installed_version(package)
        if actual != expected:
            raise ValidationError(
                f"Runtime incompatible: {package}={actual}, version attendue {expected}."
            )

    features_path = TCGA / "selected_features.json"
    selected = json.loads(features_path.read_text(encoding="utf-8-sig"))
    sys.path.insert(0, str(TCGA))
    from custom_transformers import ExactDuplicateRemover, OmicsPreprocessor

    import __main__

    __main__.ExactDuplicateRemover = ExactDuplicateRemover
    __main__.OmicsPreprocessor = OmicsPreprocessor

    models = {}
    encoders = {}
    input_features = {}
    print("Runtime TCGA compatible.")
    for target, (model_file, encoder_file) in TARGETS.items():
        model_path, encoder_path = TCGA / model_file, TCGA / encoder_file
        if not model_path.is_file() or not encoder_path.is_file():
            raise ValidationError(f"{target}: artefact manquant.")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = joblib.load(model_path)
            encoder = joblib.load(encoder_path)
        if caught:
            details = "; ".join(str(item.message) for item in caught)
            raise ValidationError(f"{target}: avertissement pendant le chargement: {details}")

        if not hasattr(model, "named_steps") or "preprocessing" not in model.named_steps:
            raise ValidationError(f"{target}: pipeline de prétraitement exporté absent.")
        preprocessing = model.named_steps["preprocessing"]
        raw_columns = list(preprocessing.feature_names_in_)
        output_columns = list(preprocessing.get_feature_names_out())
        if len(selected[target]) != 100 or output_columns != selected[target]:
            raise ValidationError(
                f"{target}: les 100 sorties du prétraitement ne correspondent pas à selected_features.json."
            )
        if len(raw_columns) != len(set(raw_columns)):
            raise ValidationError(f"{target}: colonnes d'entrée du pipeline dupliquées.")

        roundtrip = encoder.inverse_transform(encoder.transform(encoder.classes_))
        if not np.array_equal(roundtrip, encoder.classes_):
            raise ValidationError(f"{target}: aller-retour de l'encodeur incorrect.")

        models[target] = model
        encoders[target] = encoder
        input_features[target] = raw_columns
        print(
            f"{target}: modèle et encodeur chargés; entrée brute={len(raw_columns)}; "
            f"sortie prétraitée={len(output_columns)}; classes={list(map(str, encoder.classes_))}"
        )

    if not args.input.is_file():
        raise ValidationError(f"CSV introuvable: {args.input}")
    with args.input.open("r", encoding="utf-8-sig", newline="") as stream:
        try:
            header = next(csv.reader(stream))
        except StopIteration:
            raise ValidationError("CSV vide: en-tête absent.")
    if len(header) != len(set(header)):
        raise ValidationError("Le CSV contient des noms de colonnes dupliqués.")

    frame = pd.read_csv(args.input)
    all_required = set().union(*(set(columns) for columns in input_features.values()))
    missing_by_target = {
        target: [name for name in columns if name not in frame.columns]
        for target, columns in input_features.items()
    }
    for target, missing in missing_by_target.items():
        if missing:
            raise ValidationError(
                f"{target}: {len(missing)} variables d'entrée brutes manquantes; "
                f"premières absentes: {', '.join(missing[:10])}"
            )
    if not all_required.issubset(frame.columns):
        raise ValidationError("Schéma du CSV incomplet.")
    if frame.empty:
        print(f"CSV au schéma brut requis: {len(frame.columns)} colonnes, 0 patient.")
        print("Aucune prédiction lancée: il faut au moins une vraie ligne patient.")
        return 0

    try:
        numeric = frame.loc[:, sorted(all_required)].apply(pd.to_numeric, errors="raise")
    except (TypeError, ValueError) as error:
        raise ValidationError(f"Les variables moléculaires doivent être numériques: {error}") from error

    patient_column = next(
        (column for column in frame.columns if column.casefold() in {"patient_id", "patient", "pid", "id"}),
        None,
    )
    patient_ids = (
        frame[patient_column].astype(str).tolist()
        if patient_column
        else [str(index + 1) for index in range(len(frame))]
    )
    print(
        f"CSV validé: {len(frame)} patients; {len(all_required)} variables brutes distinctes. "
        "Les valeurs manquantes sont transmises aux imputations médianes déjà ajustées dans les pipelines."
    )

    failures = []
    for target, (model_file, encoder_file) in TARGETS.items():
        columns = input_features[target]
        x = numeric.loc[:, columns]
        model, encoder = models[target], encoders[target]
        try:
            encoded = model.predict(x)
            if not hasattr(model, "predict_proba"):
                raise ValidationError("predict_proba indisponible.")
            probabilities = np.asarray(model.predict_proba(x), dtype=float)
            labels = encoder.inverse_transform(np.asarray(encoded, dtype=int))
            decoded_classes = encoder.inverse_transform(np.asarray(model.classes_, dtype=int))
            if probabilities.shape != (len(frame), len(decoded_classes)):
                raise ValidationError(f"dimensions de probabilités inattendues: {probabilities.shape}")
            if not np.isfinite(probabilities).all():
                raise ValidationError("probabilités non finies.")
            if ((probabilities < 0) | (probabilities > 1)).any():
                raise ValidationError("probabilités hors de [0, 1].")
            if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6, rtol=1e-6):
                raise ValidationError("la somme des probabilités diffère de 1.")
            print(f"\n{target}: predict et predict_proba validés ({len(labels)} patients)")
            for patient_id, label, row in zip(patient_ids, labels, probabilities):
                by_class = {
                    str(class_name): float(probability)
                    for class_name, probability in zip(decoded_classes, row)
                }
                print(f"  {patient_id}: classe={label}; probabilités={by_class}")
        except Exception as error:
            failures.append(f"{target}: {type(error).__name__}: {error}")
            print(f"{target}: ÉCHEC - {failures[-1]}")

    if failures:
        print("\nStatut global: échec d'au moins un test.")
        return 1
    print("\nStatut global: prédictions et probabilités vérifiées; aucune métrique de performance calculée.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ValidationError as error:
        print(f"VALIDATION BLOQUÉE: {error}", file=sys.stderr)
        raise SystemExit(2)

