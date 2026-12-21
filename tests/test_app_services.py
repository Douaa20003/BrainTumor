import pytest
from brain_tumor_ai.services.auth import init_db,register,authenticate
from brain_tumor_ai.services.store import add_message

def test_auth_and_contact(tmp_path,monkeypatch):
    from brain_tumor_ai.services import auth
    monkeypatch.setattr(auth,"DB",tmp_path/"test.sqlite")
    init_db(); register("Test","test@example.org","secure-password-123")
    assert authenticate("test@example.org","secure-password-123")=="test@example.org"
    assert authenticate("test@example.org","wrong-password") is None
    with pytest.raises(ValueError):register("Other","test@example.org","secure-password-123")
