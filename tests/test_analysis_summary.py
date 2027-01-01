from brain_tumor_ai.services.auth import init_db
from brain_tumor_ai.services.store import add_analysis, analysis_summary

def test_analysis_summary_counts_by_modality_and_user(tmp_path,monkeypatch):
    from brain_tumor_ai.services import auth
    monkeypatch.setattr(auth,"DB",tmp_path/"summary.sqlite")
    init_db()
    add_analysis("alice@example.org","IRM 3D",{"ok":True})
    add_analysis("alice@example.org","IRM 3D",{"ok":True})
    add_analysis("alice@example.org","Biomarqueurs TCGA",{"ok":True})
    add_analysis("bob@example.org","IRM 2D",{"ok":True})
    assert analysis_summary("alice@example.org")=={"total":3,"IRM 3D":2,"Biomarqueurs TCGA":1}
    assert analysis_summary("bob@example.org")=={"total":1,"IRM 2D":1}
