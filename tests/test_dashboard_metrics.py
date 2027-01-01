import pytest

from brain_tumor_ai.services import auth
from brain_tumor_ai.services.auth import init_db
from brain_tumor_ai.services.store import (
    add_analysis,
    create_conversation,
    dashboard_metrics,
)


def _create_user(email, role="chercheur"):
    with auth._conn() as connection:
        connection.execute(
            "INSERT INTO users(email,name,password_hash,salt,role,active) VALUES(?,?,?,?,?,1)",
            (email, email.split("@", 1)[0], "test-hash", "", role),
        )


def test_dashboard_metrics_are_user_scoped_and_documents_are_untracked(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "dashboard.sqlite")
    init_db()
    _create_user("alice@example.org")
    _create_user("bob@example.org")
    add_analysis("alice@example.org", "Biomarqueurs TCGA", [{"label": "IDH"}], status="completed")
    add_analysis("bob@example.org", "IRM 2D", [{"label": "G3"}], status="failed")
    create_conversation("alice@example.org", "Question Alice")
    create_conversation("bob@example.org", "Question Bob")

    metrics = dashboard_metrics("alice@example.org")

    assert metrics["documents"] is None
    assert metrics["conversations"] == 1
    assert metrics["recent_conversations"] == 1
    assert metrics["analyses"] == 1
    assert metrics["analysis_statuses"] == {"completed": 1}
    assert {item["user_email"] for item in metrics["recent_activity"]} == {"alice@example.org"}
    assert metrics["users"] is None


def test_admin_dashboard_aggregates_platform_counts_without_exposing_chat_titles(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "admin-dashboard.sqlite")
    init_db()
    _create_user("admin@example.org", "admin")
    _create_user("alice@example.org")
    add_analysis("admin@example.org", "Biomarqueurs TCGA", [], status="completed")
    add_analysis("alice@example.org", "IRM 2D", [], status="failed")
    create_conversation("admin@example.org", "Conversation privée admin")
    create_conversation("alice@example.org", "Conversation privée Alice")

    metrics = dashboard_metrics("admin@example.org", admin=True)

    assert metrics["conversations"] == 2
    assert metrics["analyses"] == 2
    assert metrics["analysis_statuses"] == {"completed": 1, "failed": 1}
    assert metrics["users"] == {"total": 2, "active": 2}
    assert "Conversation privée Alice" not in {item["name"] for item in metrics["recent_activity"]}
    assert {item["user_email"] for item in metrics["recent_activity"]} == {
        "admin@example.org",
        "alice@example.org",
    }


def test_non_admin_cannot_request_platform_dashboard(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "non-admin-dashboard.sqlite")
    init_db()
    _create_user("alice@example.org")

    with pytest.raises(PermissionError):
        dashboard_metrics("alice@example.org", admin=True)


def test_dashboard_trends_use_event_dates_and_exclude_activity_older_than_30_days(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "dashboard-dates.sqlite")
    init_db()
    _create_user("alice@example.org")

    analysis_ids = [
        add_analysis("alice@example.org", "TCGA", [], status="completed")
        for _ in range(3)
    ]
    conversation_ids = [
        create_conversation("alice@example.org", f"Conversation {index}")
        for index in range(3)
    ]
    with auth._conn() as connection:
        for record_id, days_ago in zip(analysis_ids, (1, 8, 31)):
            connection.execute(
                "UPDATE analyses SET created_at=datetime('now',?),status='completed' WHERE id=?",
                (f"-{days_ago} days", record_id),
            )
        for record_id, days_ago in zip(conversation_ids, (2, 9, 31)):
            connection.execute(
                "UPDATE chat_conversations SET created_at=datetime('now','-40 days'),updated_at=datetime('now',?) WHERE id=?",
                (f"-{days_ago} days", record_id),
            )

    metrics = dashboard_metrics("alice@example.org")

    assert metrics["trends"]["analyses"] == {"current": 1, "previous": 1}
    assert metrics["trends"]["conversations"] == {"current": 1, "previous": 1}
    assert metrics["recent_conversations"] == 1
    assert len(metrics["activity_by_day"]) == 4
    assert {item["kind"] for item in metrics["activity_by_day"]} == {"Analyses", "Conversations"}


def test_dashboard_counts_only_completed_mri_outputs_and_real_predicted_classes(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "DB", tmp_path / "mri-analysis-dashboard.sqlite")
    init_db()
    _create_user("alice@example.org")
    _create_user("bob@example.org")

    add_analysis(
        "alice@example.org",
        "IRM 2D",
        [{"label": "grade-alpha"}, {"label": "grade-beta"}],
        status="completed",
        model_name="validated-2d-model",
    )
    add_analysis(
        "alice@example.org",
        "IRM 3D",
        {"input_count": 1, "predictions": [{"label": "idh-class-a"}]},
        status="completed",
    )
    add_analysis(
        "alice@example.org",
        "IRM 2D",
        [{"label": "must-not-count"}],
        status="failed",
    )
    add_analysis(
        "bob@example.org",
        "IRM 2D",
        [{"label": "other-user-class"}],
        status="completed",
    )

    metrics = dashboard_metrics("alice@example.org")

    assert metrics["mri_images_analyzed"] == 2
    assert metrics["mri_volumes_analyzed"] == 1
    assert {item["modality"]: item["analyses"] for item in metrics["analysis_by_modality"]} == {
        "IRM 2D": 2,
        "IRM 3D": 1,
    }
    assert {
        (item["modality"], item["class"]): item["count"]
        for item in metrics["predicted_class_distribution"]
    } == {
        ("IRM 2D", "grade-alpha"): 1,
        ("IRM 2D", "grade-beta"): 1,
        ("IRM 3D", "idh-class-a"): 1,
    }
    assert len(metrics["analysis_history"]) == 3
    assert {item["user_email"] for item in metrics["analysis_history"]} == {None}
