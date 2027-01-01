from brain_tumor_ai.services.models import search_catalog, tcga_feature_requirements, tcga_inference_status

def test_search_catalog_only_returns_matching_model_metadata():
    assert any(item['name']=='IRM 3D' for item in search_catalog('irm 3d'))
    assert any(item['name']=='TCGA' for item in search_catalog('biomarqueurs'))
    assert search_catalog('nom patient')==[]

def test_tcga_feature_contract_uses_persisted_columns():
    for target in ("IDH","MGMT","GRADE"):
        columns=tcga_feature_requirements(target)
        assert len(columns)==100
        assert len(set(columns))==100

def test_tcga_inference_status_is_explicit():
    status=tcga_inference_status()
    assert isinstance(status["available"],bool)
    assert status["reason"]
