from __future__ import annotations

import argparse
import json
import sys
import warnings
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
TCGA = ROOT / "models" / "exported" / "tcga"
MODEL_FILES = {
    "IDH": ("idh_model.joblib", "idh_encoder.joblib"),
    "MGMT": ("mgmt_model.joblib", "mgmt_encoder.joblib"),
    "GRADE": ("grade_model.joblib", "grade_encoder.joblib"),
}


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "absent"


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit et smoke test indépendant des exports TCGA.")
    parser.add_argument("--csv", type=Path, help="CSV patient avec les variables requises pour une ou plusieurs cibles.")
    args = parser.parse_args()

    requirements = {}
    for line in (TCGA / "requirements_tcga.txt").read_text(encoding="utf-8").splitlines():
        package, separator, expected = line.partition("==")
        if separator:
            requirements[package.strip()] = expected.strip()

    print("=== Versions ===")
    mismatches = []
    for package, expected in requirements.items():
        actual = package_version(package)
        state = "OK" if actual == expected else "INCOMPATIBLE"
        print(f"{package}: {actual} (attendu {expected}) [{state}]")
        if actual != expected:
            mismatches.append(f"{package} {actual}, attendu {expected}")

    features = json.loads((TCGA / "selected_features.json").read_text(encoding="utf-8-sig"))
    print("\n=== Contrats de variables ===")
    for target in MODEL_FILES:
        columns = features[target]
        print(f"{target}: {len(columns)} variables ordonnees, {len(set(columns))} uniques")

    frame = None
    if args.csv:
        frame = pd.read_csv(args.csv)
        print(f"\n=== CSV: {args.csv} ===")
        print(f"Lignes: {len(frame)}; colonnes: {len(frame.columns)}")
        for target in MODEL_FILES:
            missing = [column for column in features[target] if column not in frame.columns]
            print(f"{target}: {'schema complet' if not missing else f'{len(missing)} colonnes manquantes'}")
            if missing:
                print("  Premieres absentes: " + ", ".join(missing[:10]))
        if frame.empty:
            print("Aucune ligne patient: aucune prediction ne sera lancee.")

    sys.path.insert(0, str(TCGA))
    from custom_transformers import ExactDuplicateRemover, OmicsPreprocessor

    import __main__

    __main__.ExactDuplicateRemover = ExactDuplicateRemover
    __main__.OmicsPreprocessor = OmicsPreprocessor

    print("\n=== Chargement des six artefacts ===")
    loaded = {}
    load_errors = {}
    for target, (model_name, encoder_name) in MODEL_FILES.items():
        for name in (model_name, encoder_name):
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    loaded[name] = joblib.load(TCGA / name)
                print(f"CHARGE: {name} [{type(loaded[name]).__name__}]")
                for item in caught:
                    print(f"  AVERTISSEMENT: {item.message}")
            except Exception as error:
                load_errors[name] = f"{type(error).__name__}: {error}"
                print(f"ECHEC: {name}: {load_errors[name]}")

    can_predict = not mismatches and not load_errors and frame is not None and not frame.empty
    if can_predict:
        print("\n=== Predictions ===")
        for target, (model_name, encoder_name) in MODEL_FILES.items():
            if model_name not in loaded or encoder_name not in loaded:
                print(f"{target}: prediction impossible, artefact non charge")
                continue
            columns = features[target]
            missing = [column for column in columns if column not in frame.columns]
            if missing:
                print(f"{target}: prediction ignoree, {len(missing)} variables absentes")
                continue
            model, encoder = loaded[model_name], loaded[encoder_name]
            x = frame.loc[:, columns]
            encoded = model.predict(x)
            labels = encoder.inverse_transform(encoded)
            probabilities = model.predict_proba(x) if hasattr(model, "predict_proba") else None
            classes = (
                encoder.inverse_transform(model.classes_)
                if probabilities is not None and hasattr(encoder, "inverse_transform")
                else getattr(model, "classes_", [])
            )
            print(f"{target}: {len(labels)} predictions")
            for index, label in enumerate(labels[:20]):
                by_class = (
                    {str(name): float(value) for name, value in zip(classes, probabilities[index])}
                    if probabilities is not None
                    else None
                )
                print(f"  ligne {index + 1}: {label}; probabilites={by_class}")
            if len(labels) > 20:
                print(f"  ... {len(labels) - 20} lignes supplementaires non affichees")
    elif mismatches:
        print("\nPredictions non lancees: runtime incompatible.")
    elif load_errors:
        print("\nPredictions non lancees: au moins un artefact n a pas ete charge.")
    elif frame is None:
        print("\nPredictions non lancees: aucun CSV patient fourni.")
    elif frame.empty:
        print("\nPredictions non lancees: le CSV ne contient aucune ligne patient.")

    if mismatches:
        print("\nSTATUT: INCOMPATIBLE - " + "; ".join(mismatches))
        return 2
    if load_errors:
        print("\nSTATUT: un ou plusieurs artefacts n'ont pas pu etre charges.")
        return 3
    if frame is None or frame.empty:
        print("\nSTATUT: artefacts charges; prediction non testee faute de lignes patient.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

