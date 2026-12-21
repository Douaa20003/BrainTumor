from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[3]/'models'
def inventory():
    specs=[]
    for key,path in [('IRM 2D',ROOT/'checkpoints/irm_2d'),('IRM 3D',ROOT/'checkpoints/irm_3d'),('TCGA',ROOT/'exported/tcga')]:
        specs.append({'name':key,'available':path.exists(),'files':[p.name for p in path.iterdir() if p.is_file()] if path.exists() else []})
    return specs

def tcga_predict(modality,frame):
    """Predict from exact named input feature columns; no imputation/scaler is invented."""
    try: import joblib
    except ImportError as e: raise RuntimeError('Installer les dépendances TCGA (joblib, scikit-learn).') from e
    p=ROOT/'exported/tcga'; selected=json.loads((p/'selected_features.json').read_text(encoding='utf-8-sig'))
    key=modality.upper(); model=joblib.load(p/f'{key.lower()}_model.joblib')
    features=selected[key]; missing=[x for x in features if x not in frame.columns]
    if missing: raise ValueError(f'{len(missing)} features manquantes; première: {missing[0]}')
    x=frame[features]
    pred=model.predict(x)
    proba=model.predict_proba(x) if hasattr(model,'predict_proba') else None
    enc=joblib.load(p/f'{key.lower()}_encoder.joblib')
    labels=enc.inverse_transform(pred) if hasattr(enc,'inverse_transform') else pred
    return [{'label':str(y),'probabilities':list(map(float,q)) if proba is not None else None} for y,q in zip(labels,proba if proba is not None else [None]*len(labels))]


def search_catalog(query: str):
    """Search only public model metadata and artifact names; never user data."""
    term=query.strip().casefold()
    if not term:return []
    descriptions={"IRM 2D":"images 2D classification checkpoint","IRM 3D":"volumes MRI checkpoint","TCGA":"biomarqueurs mol?culaires IDH MGMT grade"}
    return [{"name":m["name"],"description":descriptions.get(m["name"],"mod?le"),"available":m["available"]}
            for m in inventory() if term in m["name"].casefold() or term in descriptions.get(m["name"],"").casefold() or any(term in f.casefold() for f in m["files"])]
