from pathlib import Path

from streamlit.testing.v1 import AppTest

from brain_tumor_ai.services import ollama

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


def _open_public_chat():
    app = AppTest.from_file(str(APP_PATH)).run(timeout=60)
    app.session_state["public_chat_popover"] = True
    return app.run(timeout=60)


def test_public_chat_sends_messages_keeps_history_and_starts_new_conversation(monkeypatch):
    prompts = []

    def fake_ask(prompt):
        prompts.append(prompt)
        return "Réponse **Markdown**."

    monkeypatch.setattr(ollama, "ask", fake_ask)
    app = _open_public_chat()
    app.text_input(key="public_chat_prompt").set_value("Question de test")
    app.button(key="FormSubmitter:landing_ollama_chat-Envoyer").click().run(timeout=60)

    messages = app.session_state["public_chat"]
    assert [message["role"] for message in messages] == ["user", "assistant"]
    assert messages[0]["content"] == "Question de test"
    assert messages[1]["content"] == "Réponse **Markdown**."
    assert all(message["time"] for message in messages)
    assert "Question de test" in prompts[0]

    app.text_input(key="public_chat_prompt").set_value("Deuxième question")
    app.button(key="FormSubmitter:landing_ollama_chat-Envoyer").click().run(timeout=60)
    assert [message["role"] for message in app.session_state["public_chat"]] == [
        "user",
        "assistant",
        "user",
        "assistant",
    ]

    app.button(key="public_chat_new").click().run(timeout=60)
    assert app.session_state["public_chat"] == []

    app.pills(key="public_chat_suggestions").set_value(
        "Quels sont les datasets disponibles ?"
    ).run(timeout=60)
    assert app.session_state["public_chat"][0]["content"] == "Quels sont les datasets disponibles ?"
    assert len(prompts) == 3


def test_public_chat_shows_ollama_errors_without_dropping_user_message(monkeypatch):
    def fail_ask(prompt):
        raise RuntimeError("Ollama indisponible pour le test")

    monkeypatch.setattr(ollama, "ask", fail_ask)
    app = _open_public_chat()
    app.text_input(key="public_chat_prompt").set_value("Question de test")
    app.button(key="FormSubmitter:landing_ollama_chat-Envoyer").click().run(timeout=60)

    assert not app.exception
    assert app.session_state["public_chat"][0]["content"] == "Question de test"
    assert any("Ollama indisponible pour le test" in error.value for error in app.error)
