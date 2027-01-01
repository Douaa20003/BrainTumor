from pathlib import Path
import json, hashlib, functools, importlib.metadata, importlib.util, sys
ROOT=Path(__file__).resolve().parents[3]/'models'
TCGA=ROOT/'exported'/'tcga'
if str(TCGA) not in sys.path: sys.path.insert(0,str(TCGA))

def _sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()

@functools.lru_cache(maxsize=16)
def _load_joblib(path_text,mtime_ns,size):
    import joblib
    import __main__
    try:
        from custom_transformers import ExactDuplicateRemover, OmicsPreprocessor
        __main__.ExactDuplicateRemover=ExactDuplicateRemover
        __main__.OmicsPreprocessor=OmicsPreprocessor
    except ImportError as error:
        raise RuntimeError('custom_transformers.py absent ou incompatible avec les exports TCGA.') from error
    path=Path(path_text)
    trusted={(ROOT/'exported'/'tcga').resolve(),(ROOT/'checkpoints'/'irm_3d').resolve(),(ROOT/'checkpoints'/'irm_2d').resolve()}
    if path.parent.resolve() not in trusted: raise ValueError('Le modèle doit résider dans un dossier de confiance du projet.')
    return joblib.load(path)

def model_metadata(paths):
    versions={}
    for package in ('scikit-learn','xgboost','torch'):
        try: versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package]=None
    return {'versions':versions,'artifacts':{p.name:_sha256(p) for p in paths if p.is_file()}}

def _validate_tcga_runtime():
    mismatches=[]
    requirements=TCGA/'requirements_tcga.txt'
    if not requirements.exists(): raise RuntimeError('Contrat de versions TCGA absent : requirements_tcga.txt.')
    for line in requirements.read_text(encoding='utf-8').splitlines():
        package,sep,expected=line.partition('==')
        if not sep: continue
        try: actual=importlib.metadata.version(package.strip())
        except importlib.metadata.PackageNotFoundError: actual='absent'
        if actual!=expected.strip(): mismatches.append(f'{package.strip()} {actual} (attendu {expected.strip()})')
    if mismatches: raise RuntimeError('Versions incompatibles avec les exports TCGA : '+', '.join(mismatches)+'. Installez les versions indiquées dans requirements_tcga.txt dans un environnement isolé.')

def tcga_inference_status():
    """Describe whether this checkout has a complete, compatible TCGA runtime."""
    try:
        _validate_tcga_runtime()
        missing=[name for name in ('selected_features.json','custom_transformers.py','idh_model.joblib','idh_encoder.joblib','mgmt_model.joblib','mgmt_encoder.joblib','grade_model.joblib','grade_encoder.joblib') if not (TCGA/name).is_file()]
        if missing: raise RuntimeError('Artefacts TCGA absents : '+', '.join(missing)+'.')
        for package,module in [('joblib','joblib'),('scikit-learn','sklearn')]:
            if importlib.util.find_spec(module) is None: raise RuntimeError(f'Dependance absente : {package}.')
    except (RuntimeError, OSError) as error:
        return {'available':False,'reason':str(error)}
    return {'available':True,'reason':'Les artefacts et versions TCGA correspondent au contrat du projet.'}
def inventory():
    specs=[]
    for key,path in [('IRM 2D',ROOT/'checkpoints/irm_2d'),('IRM 3D',ROOT/'checkpoints/irm_3d'),('TCGA',ROOT/'exported/tcga')]:
        specs.append({'name':key,'available':path.exists(),'files':[p.name for p in path.iterdir() if p.is_file()] if path.exists() else []})
    return specs

def tcga_predict(modality,frame):
    """Predict from exact named input feature columns; no imputation/scaler is invented."""
    try: import joblib
    except ImportError as e: raise RuntimeError('Installer les dépendances TCGA (joblib, scikit-learn).') from e
    _validate_tcga_runtime()
    p=TCGA; selected=json.loads((p/'selected_features.json').read_text(encoding='utf-8-sig'))
    key=modality.upper()
    if key not in {"IDH","MGMT","GRADE"}:raise ValueError("Cible TCGA inconnue; choisir IDH, MGMT ou GRADE.")
    if frame.empty:raise ValueError("Le CSV ne contient aucune ligne à analyser.")
    model_path=p/f'{key.lower()}_model.joblib'
    model=_load_joblib(str(model_path),model_path.stat().st_mtime_ns,model_path.stat().st_size)
    features=selected[key]; missing=[x for x in features if x not in frame.columns]
    if missing: raise ValueError(f'{len(missing)} features manquantes; première: {missing[0]}')
    x=frame[features]
    pred=model.predict(x)
    proba=model.predict_proba(x) if hasattr(model,'predict_proba') else None
    encoder_path=p/f'{key.lower()}_encoder.joblib'
    enc=_load_joblib(str(encoder_path),encoder_path.stat().st_mtime_ns,encoder_path.stat().st_size)
    labels=enc.inverse_transform(pred) if hasattr(enc,'inverse_transform') else pred
    classes=list(map(str,enc.inverse_transform(model.classes_))) if proba is not None and hasattr(enc,'inverse_transform') else list(map(str,getattr(model,'classes_',[])))
    metadata=model_metadata([model_path,encoder_path])
    return [{'label':str(y),'class_labels':classes,'probabilities':list(map(float,q)) if proba is not None else None,'probability_by_class':{name:float(value) for name,value in zip(classes,q)} if proba is not None else None,'model':model_path.name,'sha256':metadata['artifacts'][model_path.name],'versions':metadata['versions']} for y,q in zip(labels,proba if proba is not None else [None]*len(labels))]

def tcga_feature_requirements(modality):
    """Return the persisted, ordered feature contract for one exported TCGA estimator."""
    key=modality.upper()
    if key not in {"IDH","MGMT","GRADE"}:raise ValueError("Cible TCGA inconnue; choisir IDH, MGMT ou GRADE.")
    selected=json.loads((ROOT/'exported/tcga/selected_features.json').read_text(encoding='utf-8-sig'))
    return selected[key]


def search_catalog(query: str):
    """Search only public model metadata and artifact names; never user data."""
    term=query.strip().casefold()
    if not term:return []
    descriptions={"IRM 2D":"images 2D classification checkpoint","IRM 3D":"volumes MRI checkpoint","TCGA":"biomarqueurs mol?culaires IDH MGMT grade"}
    return [{"name":m["name"],"description":descriptions.get(m["name"],"mod?le"),"available":m["available"]}
            for m in inventory() if term in m["name"].casefold() or term in descriptions.get(m["name"],"").casefold() or any(term in f.casefold() for f in m["files"])]
