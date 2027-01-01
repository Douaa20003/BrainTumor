from brain_tumor_ai.services.auth import init_db,register,authenticate
from brain_tumor_ai.services.store import add_analysis,recent_history,analysis_summary

def test_username_login_and_validation(tmp_path,monkeypatch):
    from brain_tumor_ai.services import auth
    monkeypatch.setattr(auth,"DB",tmp_path/"users.sqlite")
    init_db();register("Doe","doe@example.org","SecurePass123!",username="doe",phone="+212600000000",consent=True)
    assert authenticate("doe","SecurePass123!")=="doe@example.org"
    assert authenticate("+212600000000","SecurePass123!")=="doe@example.org"
    assert authenticate("doe","bad") is None
    try:register("Other","other@example.org","SecurePass123!",username="doe")
    except ValueError:pass
    else:assert False,"duplicate username accepted"

def test_history_is_user_scoped(tmp_path,monkeypatch):
    from brain_tumor_ai.services import auth
    monkeypatch.setattr(auth,"DB",tmp_path/"history.sqlite")
    init_db();add_analysis("a@example.org","Biomarqueurs TCGA",[{"label":"ok"}])
    assert analysis_summary("a@example.org")["total"]==1
    assert analysis_summary("b@example.org")["total"]==0
    assert len(recent_history("a@example.org"))==1
    assert recent_history("b@example.org")==[]

def test_registration_persists_cin_and_existing_schema_migrates(tmp_path,monkeypatch):
    from brain_tumor_ai.services import auth
    monkeypatch.setattr(auth,"DB",tmp_path/"cin.sqlite")
    init_db()
    register("Doe","doe@example.org","SecurePass123!",first_name="Jane",cin="ab1234",sex="Femme",purpose="Chercheur",consent=True)
    with auth._conn() as connection:
        row=connection.execute("SELECT first_name,cin,sex,purpose FROM users WHERE email=?",("doe@example.org",)).fetchone()
    assert tuple(row)==("Jane","AB1234","Femme","Chercheur")
    assert authenticate("doe@example.org","SecurePass123!")=="doe@example.org"
    try:register("Roe","roe@example.org","SecurePass123!",cin="ab1234")
    except ValueError as error:assert "CIN" in str(error)
    else:assert False,"duplicate CIN accepted"

def test_profile_password_and_account_deletion_are_user_scoped(tmp_path,monkeypatch):
    from brain_tumor_ai.services import auth
    monkeypatch.setattr(auth,"DB",tmp_path/"account.sqlite")
    init_db()
    register("Doe","doe@example.org","SecurePass123!",first_name="Jane",cin="AB1234",consent=True)
    register("Roe","roe@example.org","SecurePass123!",first_name="John",consent=True)
    add_analysis("doe@example.org","IRM 2D",{"result":"recorded"},exam_id="EX-1",model_name="test")
    add_analysis("roe@example.org","IRM 3D",{"result":"recorded"})
    auth.update_user_profile("doe@example.org",name="Doe Updated",first_name="Jane",cin="CD5678",sex="Femme",purpose="Chercheur")
    assert auth.get_user_profile("doe@example.org")["name"]=="Doe Updated"
    auth.change_password("doe@example.org","SecurePass123!","NewSecure456!")
    assert authenticate("doe@example.org","NewSecure456!")=="doe@example.org"
    auth.delete_user("doe@example.org")
    assert auth.get_user_profile("doe@example.org") is None
    assert recent_history("doe@example.org")==[]
    assert len(recent_history("roe@example.org"))==1
