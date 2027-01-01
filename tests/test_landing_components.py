from pathlib import Path
from app.landing_components import (
    PROJECT_SLIDES,
    FEATURES,
    render_project_carousel,
    render_feature_ticker,
    search_sections,
)

def test_landing_carousel_catalog_and_assets():
    assert len(PROJECT_SLIDES) == 12
    assert len(FEATURES) == 8
    for _, _, _, image, _ in PROJECT_SLIDES:
        assert (Path("app/static/images/carousel") / image).is_file()
    for _, _, image in FEATURES:
        assert ((Path("app/static/images/carousel") / image).is_file()
                or (Path("app/static") / image).is_file())

def test_components_render_expected_slide_and_card_counts():
    captured = []
    render_project_carousel(lambda source, **kwargs: captured.append(source))
    render_feature_ticker(lambda source, **kwargs: captured.append(source))
    assert captured[0].count("class='carousel-item") == 12
    assert captured[0].count("data-slide-to=") == 12
    assert "data-autoplay='5000'" in captured[0]
    assert "setInterval" in captured[0]
    assert captured[1].count("class='feature-card'") == 16


def test_search_returns_matching_sections_and_model_names():
    sections = search_sections("MGMT")
    assert any(item["title"] == "Biomarqueurs TCGA" and item["href"] == "#fonctionnalites" for item in sections)
    models = [{"name": "IRM 3D", "available": True, "files": ["checkpoint.pt"]}]
    results = search_sections("checkpoint.pt", models)
    assert any(item["title"] == "IRM 3D" and "disponibles" in item["description"] for item in results)
    assert search_sections("terme inexistant") == []
