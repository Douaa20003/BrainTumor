"""Import and persistence contract for the authentication/session service."""
from brain_tumor_ai.services.auth import (
    authenticate,
    change_password,
    create_session,
    delete_user,
    get_user_profile,
    init_db,
    register,
    revoke_session,
    update_user_profile,
    validate_session,
)


def test_auth_exports_and_session_lifecycle(tmp_path, monkeypatch):
    from brain_tumor_ai.services import auth

    monkeypatch.setattr(auth, "DB", tmp_path / "auth.sqlite3")
    init_db()
    register("Example", "example@test.org", "Password-123!", first_name="Ada", consent=True)

    assert authenticate("example@test.org", "Password-123!") == "example@test.org"
    assert authenticate("example@test.org", "incorrect") is None

    token = create_session("example@test.org")
    assert validate_session(token) == "example@test.org"
    revoke_session(token)
    assert validate_session(token) is None

    # These imports are part of the same supported auth API used by Streamlit.
    assert get_user_profile("example@test.org")["email"] == "example@test.org"
    update_user_profile("example@test.org", name="Example Updated", first_name="Ada")
    change_password("example@test.org", "Password-123!", "Password-456!")
    assert authenticate("example@test.org", "Password-456!") == "example@test.org"
    delete_user("example@test.org")
    assert get_user_profile("example@test.org") is None
