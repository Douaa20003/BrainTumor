import pytest
from brain_tumor_ai.services.auth import init_db,register,authenticate
from brain_tumor_ai.services.store import add_message, add_chat_message, chat_history, create_conversation, list_conversations

def test_auth_and_contact(tmp_path,monkeypatch):
    from brain_tumor_ai.services import auth
    monkeypatch.setattr(auth,"DB",tmp_path/"test.sqlite")
    init_db(); register("Test","test@example.org","secure-password-123")
    assert authenticate("test@example.org","secure-password-123")=="test@example.org"
    assert authenticate("test@example.org","wrong-password") is None
    with pytest.raises(ValueError):register("Other","test@example.org","secure-password-123")
    add_message("Test","test@example.org","[Support] Import", "Le formulaire a enregistre ce message.")
    with auth._conn() as c:
        message=c.execute("SELECT name,email,subject,message FROM contact ORDER BY id DESC LIMIT 1").fetchone()
    assert tuple(message)==("Test","test@example.org","[Support] Import","Le formulaire a enregistre ce message.")


def test_conversations_are_isolated_and_user_scoped(tmp_path,monkeypatch):
    from brain_tumor_ai.services import auth
    monkeypatch.setattr(auth,"DB",tmp_path/"conversations.sqlite")
    init_db()
    with auth._conn() as c:
        assert c.execute("PRAGMA user_version").fetchone()[0]==4
        assert c.execute(
            "SELECT count(*) FROM sqlite_master WHERE type='table' "
            "AND name IN ('patients','examinations')"
        ).fetchone()[0] == 2
    first=create_conversation("alice@example.org")
    second=create_conversation("alice@example.org")
    add_chat_message("alice@example.org","user","Question one",first)
    add_chat_message("alice@example.org","assistant","Answer one",first)
    add_chat_message("alice@example.org","user","Question two",second)
    assert [item["content"] for item in chat_history("alice@example.org",conversation_id=first)]==["Question one","Answer one"]
    assert [item["content"] for item in chat_history("alice@example.org",conversation_id=second)]==["Question two"]
    assert len(list_conversations("alice@example.org"))==2
    with pytest.raises(ValueError):add_chat_message("bob@example.org","user","Not allowed",first)


def test_legacy_flat_chat_history_migrates_once(tmp_path,monkeypatch):
    from brain_tumor_ai.services import auth
    monkeypatch.setattr(auth,"DB",tmp_path/"legacy-chat.sqlite")
    init_db()
    with auth._conn() as c:
        c.executemany("INSERT INTO chat_history(user_email,role,content) VALUES(?,?,?)",[("alice@example.org","user","Old question"),("alice@example.org","assistant","Old answer")])
        c.execute("DELETE FROM chat_messages")
        c.execute("DELETE FROM chat_conversations")
    init_db()
    conversations=list_conversations("alice@example.org")
    assert len(conversations)==1
    assert conversations[0]["title"]=="Historique importe"
    assert [item["content"] for item in chat_history("alice@example.org",conversation_id=conversations[0]["id"])]==["Old question","Old answer"]
    init_db()
    assert len(chat_history("alice@example.org",conversation_id=conversations[0]["id"]))==2
