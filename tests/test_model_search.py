from brain_tumor_ai.services.models import search_catalog

def test_search_catalog_only_returns_matching_model_metadata():
    assert any(item['name']=='IRM 3D' for item in search_catalog('irm 3d'))
    assert any(item['name']=='TCGA' for item in search_catalog('biomarqueurs'))
    assert search_catalog('nom patient')==[]
