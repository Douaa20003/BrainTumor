from brain_tumor_ai.runtime import describe_runtime


def test_describe_runtime_reports_project_root() -> None:
    info = describe_runtime(".")

    assert info["root"]
    assert isinstance(info["disk_free_gb"], float)
